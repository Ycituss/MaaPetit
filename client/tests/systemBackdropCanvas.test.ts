import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { createElement as h } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { PageFrame, PageHeader } from '@/components/ui/PageFrame';
import { applyTheme } from '../src/themes';

const read = (relativePath: string) =>
  readFileSync(new URL(relativePath, import.meta.url), 'utf8');

afterEach(() => vi.unstubAllGlobals());

describe('system backdrop floating-island canvas contract (#1864)', () => {
  it('transparentizes .mp-page on desktop >= 768px under system backdrop and provides unified tint fallbacks', () => {
    const css = read('../src/obsyc.css');
    expect(css).toMatch(
      /html\[data-system-backdrop\]\s+\[data-window-platform\]:not\(\.has-background-image\):has\(\.mp-nav-rail\)\s*\{\s*background-color:\s*color-mix\(in srgb,\s*var\(--color-bg-canvas\)\s*var\(--mp-backdrop-tint,\s*0%\),\s*transparent\);/s,
    );
    expect(css).toMatch(
      /@media\s*\(min-width:\s*768px\)\s*\{\s*html\[data-system-backdrop\]\s+\[data-window-platform\]:not\(\.has-background-image\):has\(\.mp-nav-rail\)\s+\.mp-page\s*\{\s*background-color:\s*transparent;\s*\}\s*\}/s,
    );
    expect(css).toMatch(
      /@media\s*\(prefers-color-scheme:\s*light\)\s*\{\s*html\.dark\[data-mp-appearance-fallback\]\s+\[data-window-platform="macos"\]\s*\{[^}]*--mp-backdrop-tint:\s*84%;/s,
    );
    expect(css).toMatch(
      /@media\s*\(prefers-color-scheme:\s*dark\)\s*\{\s*html:not\(\.dark\)\[data-mp-appearance-fallback\]\s+\[data-window-platform="macos"\]\s*\{[^}]*--mp-backdrop-tint:\s*84%;/s,
    );
    expect(css).toMatch(
      /html\[data-system-backdrop="transparent"\]\s*\{[^}]*--mp-backdrop-tint:\s*94%;/s,
    );
    expect(css).toMatch(
      /html\[data-system-backdrop="blur"\]\s*\{[^}]*--mp-backdrop-tint:\s*36%;/s,
    );
    expect(css).toMatch(
      /@media\s*\(prefers-reduced-transparency:\s*reduce\)\s*\{[^}]*html\[data-system-backdrop\]\s+\[data-window-platform\]:not\(\.has-background-image\)\s*\{\s*--mp-backdrop-tint:\s*100%;/s,
    );
  });

  it('keeps the desktop main pane and the placeholder of a page that loads transparent', () => {
    expect(read('../src/components/shell/DesktopAppShell.tsx')).toContain(
      'className="flex-1 min-w-0 flex flex-col bg-bg-canvas md:bg-transparent overflow-hidden relative"',
    );
    // One placeholder for every page
    expect(read('../src/components/shell/PageArea.tsx')).toContain(
      'className="flex-1 min-h-0 flex items-center justify-center bg-bg-canvas md:bg-transparent text-text-secondary"',
    );
  });

  const browser = process.env.OBSYC_TEST_BROWSER;
  it.runIf(browser)(
    'computes transparent .mp-page on desktop system backdrop while preserving islands, narrow panes, and fallbacks',
    () => {
      const dist = new URL('../dist/', import.meta.url);
      const index = readFileSync(new URL('index.html', dist), 'utf8');
      const styles = [...index.matchAll(/<link rel="stylesheet"[^>]*href="\/([^"]+)"/g)].map((match) =>
        readFileSync(new URL(match[1], dist), 'utf8').replaceAll(
          'url(/assets/',
          'url(' + dist.href + 'assets/',
        ),
      );
      expect(styles.length).toBeGreaterThan(0);

      const shellMarkup = renderToStaticMarkup(
        h(
          'div',
          {
            id: 'window-root',
            'data-window-platform': 'windows',
            className: 'h-full w-full flex flex-col overflow-hidden bg-bg-canvas relative',
          },
          h(
            'div',
            { className: 'mp-nav-shell h-full min-w-0 flex min-h-0' },
            h('aside', { id: 'nav-rail', className: 'mp-nav-rail w-[196px] bg-bg-chrome' }, 'Nav'),
            h(
              'main',
              {
                id: 'main-host',
                className:
                  'flex-1 min-w-0 flex flex-col bg-bg-canvas md:bg-transparent overflow-hidden relative',
              },
              h(
                PageFrame,
                { id: 'scroll-page' },
                h(PageHeader, { title: '料理食谱' }),
                h('div', { id: 'scroll-card', className: 'mp-card p-4' }, 'Card'),
              ),
              h(
                PageFrame,
                { id: 'split-page', split: true },
                h(PageHeader, { title: '设置' }),
                h(
                  'div',
                  { className: 'mp-page-panes flex-1 flex' },
                  h('section', { id: 'island-pane', className: 'mp-island-pane flex-1' }, 'Pane'),
                ),
              ),
              h(
                'div',
                {
                  id: 'loading-fallback',
                  className:
                    'flex-1 min-h-0 flex items-center justify-center bg-bg-canvas md:bg-transparent text-text-secondary',
                  role: 'status',
                },
                'Loading',
              ),
            ),
          ),
        ),
      );

      const themes = (['light', 'dark'] as const).map((mode) => {
        const variables: Record<string, string> = {};
        const style = {
          setProperty: (key: string, value: string) => {
            variables[key] = value;
          },
        };
        vi.stubGlobal('document', {
          documentElement: { style, classList: { toggle: () => {} } },
        });
        applyTheme(mode, 'quece');
        return { mode, variables };
      });

      const runAtWidth = (width: number) => {
        const dir = mkdtempSync(join(tmpdir(), 'obsyc-backdrop-'));
        try {
          const page = join(dir, 'backdrop.html');
          writeFileSync(
            page,
            `<!doctype html><html lang="zh-CN"><meta charset="utf-8">
            <style>${styles.join('\n')}</style>
            <body>${shellMarkup}
            <script type="module">
              const root = document.documentElement;
              const win = document.getElementById('window-root');
              const rail = document.getElementById('nav-rail');
              const main = document.getElementById('main-host');
              const scrollPage = document.getElementById('scroll-page');
              const splitPage = document.getElementById('split-page');
              const header = scrollPage.querySelector('.mp-page-header');
              const pane = document.getElementById('island-pane');
              const loading = document.getElementById('loading-fallback');

              const alphaOf = (color) => {
                if (color === 'transparent') return 0;
                const match = color.match(/rgba?\\([^)]+\\)|color\\([^)]+\\)/);
                if (!match) return -1;
                const slash = color.match(/\\/\\s*([0-9.]+)\\s*\\)/);
                if (slash) return Number(slash[1]);
                const parts = color.match(/rgba\\(\\s*[0-9.]+\\s*,\\s*[0-9.]+\\s*,\\s*[0-9.]+\\s*,\\s*([0-9.]+)\\s*\\)/);
                if (parts) return Number(parts[1]);
                return 1;
              };

              const resolveVar = (expr) => {
                const probe = document.createElement('div');
                probe.style.backgroundColor = expr;
                document.body.append(probe);
                const bg = getComputedStyle(probe).backgroundColor;
                probe.remove();
                return bg;
              };

              const results = {};
              const scenarios = [
                { id: 'mica', platform: 'windows', backdrop: 'mica', wallpaper: false },
                { id: 'no-backdrop', platform: 'windows', backdrop: null, wallpaper: false },
                { id: 'wallpaper', platform: 'windows', backdrop: 'mica', wallpaper: true },
                { id: 'linux-transparent', platform: 'linux', backdrop: 'transparent', wallpaper: false },
                { id: 'linux-blur', platform: 'linux', backdrop: 'blur', wallpaper: false },
              ];

              for (const { mode, variables } of ${JSON.stringify(themes)}) {
                root.className = mode;
                root.style.colorScheme = mode;
                for (const [k, v] of Object.entries(variables)) root.style.setProperty(k, v);
                const canvasBg = resolveVar('var(--color-bg-canvas)');
                const elevatedBg = resolveVar('var(--color-bg-elevated)');
                results[mode] = { canvasBg, elevatedBg, scenarios: {} };

                for (const sc of scenarios) {
                  win.dataset.windowPlatform = sc.platform;
                  win.classList.toggle('has-background-image', sc.wallpaper);
                  if (sc.backdrop) root.dataset.systemBackdrop = sc.backdrop;
                  else delete root.dataset.systemBackdrop;

                  results[mode].scenarios[sc.id] = {
                    bodyAlpha: alphaOf(getComputedStyle(document.body).backgroundColor),
                    winBg: getComputedStyle(win).backgroundColor,
                    winAlpha: alphaOf(getComputedStyle(win).backgroundColor),
                    railBg: getComputedStyle(rail).backgroundColor,
                    railAlpha: alphaOf(getComputedStyle(rail).backgroundColor),
                    mainBg: getComputedStyle(main).backgroundColor,
                    mainAlpha: alphaOf(getComputedStyle(main).backgroundColor),
                    scrollPageBg: getComputedStyle(scrollPage).backgroundColor,
                    scrollPageAlpha: alphaOf(getComputedStyle(scrollPage).backgroundColor),
                    splitPageAlpha: alphaOf(getComputedStyle(splitPage).backgroundColor),
                    loadingAlpha: alphaOf(getComputedStyle(loading).backgroundColor),
                    headerBg: getComputedStyle(header).backgroundColor,
                    headerRadius: parseFloat(getComputedStyle(header).borderTopLeftRadius),
                    paneBg: getComputedStyle(pane).backgroundColor,
                    shellBgImage: getComputedStyle(document.querySelector('.mp-nav-shell')).backgroundImage,
                  };
                }
              }
              document.body.textContent = JSON.stringify(results);
            </script></body></html>`,
          );
          const output = execFileSync(
            browser!,
            [
              '--headless=new',
              '--disable-background-networking',
              '--no-first-run',
              '--virtual-time-budget=4000',
              `--window-size=${width},800`,
              '--dump-dom',
              pathToFileURL(page).href,
            ],
            { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] },
          );
          const match = output.match(/<body>([\s\S]*?)<\/body>/);
          expect(match).not.toBeNull();
          return JSON.parse(match![1]);
        } finally {
          rmSync(dir, { recursive: true, force: true });
        }
      };

      const desktop = runAtWidth(1280);
      for (const mode of ['light', 'dark'] as const) {
        const { canvasBg, elevatedBg, scenarios } = desktop[mode];

        // Windows 11 Mica without wallpaper: seamless transparent canvas + opaque rounded islands.
        const mica = scenarios.mica;
        expect(mica.bodyAlpha, `${mode} mica body`).toBe(0);
        expect(mica.winAlpha, `${mode} mica window`).toBe(0);
        expect(mica.mainAlpha, `${mode} mica main`).toBe(0);
        expect(mica.scrollPageAlpha, `${mode} mica .mp-page`).toBe(0);
        expect(mica.splitPageAlpha, `${mode} mica .mp-page-split`).toBe(0);
        expect(mica.loadingAlpha, `${mode} mica loading fallback`).toBe(0);
        expect(mica.railAlpha, `${mode} mica rail`).toBeGreaterThan(0.2);
        expect(mica.railAlpha, `${mode} mica rail`).toBeLessThan(0.5);
        expect(mica.headerBg, `${mode} mica header`).toBe(elevatedBg);
        expect(mica.headerRadius, `${mode} mica header radius`).toBeGreaterThan(0);
        expect(mica.paneBg, `${mode} mica island pane`).toBe(elevatedBg);

        // No system backdrop (Web UI / Win10): opaque canvas preserved.
        const solid = scenarios['no-backdrop'];
        expect(solid.winBg, `${mode} solid window`).toBe(canvasBg);
        expect(solid.scrollPageBg, `${mode} solid .mp-page`).toBe(canvasBg);

        // Wallpaper / winter-sky: .has-background-image rules still own the shell.
        const wp = scenarios.wallpaper;
        expect(wp.scrollPageAlpha, `${mode} wallpaper .mp-page`).toBe(0);
        expect(wp.shellBgImage, `${mode} wallpaper shell gradient`).not.toBe('none');

        // Linux GTK compositors: single uniform window tint, .mp-page stays transparent (no double-tint seam).
        const gtkTransparent = scenarios['linux-transparent'];
        expect(gtkTransparent.winAlpha, `${mode} linux transparent window`).toBeGreaterThan(0.9);
        expect(gtkTransparent.winAlpha, `${mode} linux transparent window`).toBeLessThan(1);
        expect(gtkTransparent.scrollPageAlpha, `${mode} linux transparent .mp-page`).toBe(0);

        const gtkBlur = scenarios['linux-blur'];
        expect(gtkBlur.winAlpha, `${mode} linux blur window`).toBeGreaterThan(0.3);
        expect(gtkBlur.winAlpha, `${mode} linux blur window`).toBeLessThan(0.45);
        expect(gtkBlur.scrollPageAlpha, `${mode} linux blur .mp-page`).toBe(0);
      }

      // Narrow (< 768px): keeps opaque main & .mp-page edge-to-edge while rail keeps backdrop.
      const narrow = runAtWidth(640);
      for (const mode of ['light', 'dark'] as const) {
        const { canvasBg, scenarios } = narrow[mode];
        const mica = scenarios.mica;
        expect(mica.mainBg, `${mode} narrow mica main`).toBe(canvasBg);
        expect(mica.scrollPageBg, `${mode} narrow mica .mp-page`).toBe(canvasBg);
        expect(mica.railAlpha, `${mode} narrow mica rail`).toBeGreaterThan(0.2);
        expect(mica.railAlpha, `${mode} narrow mica rail`).toBeLessThan(0.5);
      }
    },
  );
});
