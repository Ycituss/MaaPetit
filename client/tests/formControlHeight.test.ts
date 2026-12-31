import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { createElement as h } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, expect, it, vi } from 'vitest';
import { FileInput, HotkeyInput, NumberInput, TextInput } from '@/components/ui/FormControls';
import { OptionEditor } from '@/components/options/OptionEditor';
import { Button } from '@/components/ui/Button';
import { PageHeader } from '@/components/ui/PageFrame';
import { SelectDropdown } from '@/components/ui/SelectDropdown';
import { applyTheme } from '../src/themes';
import cooking from '../../tasks/Cooking.json';
import translations from '../../resource/i18n/en_us.json';

let count = '15';
vi.mock('@/stores/appStore', () => ({
  useAppStore: (select: (state: unknown) => unknown) => select({
    projectInterface: { controller: [], resource: [], option: cooking.option },
    instances: [], language: 'en-US', interfaceTranslations: { en_us: translations },
    resolveI18nText: (text = '') => text.startsWith('$') ? translations[text.slice(1) as keyof typeof translations] : text,
    globalOptionValues: {
      ShopBuy_Loops: { type: 'select', caseName: 'custom' },
      ShopBuy_CustomLoops: { type: 'input', values: { custom_loops: count } },
    },
  }),
}));

afterEach(() => vi.unstubAllGlobals());

function controls(state: 'normal' | 'disabled' | 'error') {
  vi.stubGlobal('isTauri', true); // Include the desktop file buttons.
  count = state === 'error' ? '1000' : '15';
  const disabled = state === 'disabled';
  const props = { disabled, onChange: () => {} };
  const label = 'Custom number of purchase loops for every selected ingredient';
  return renderToStaticMarkup(h('section', { 'data-state': state },
    h(OptionEditor, { optionKey: 'ShopBuy_Loops', globalScope: true, disabled }),
    h(SelectDropdown, { ...props, value: 'custom', options: [{ value: 'custom', label }] }),
    h(NumberInput, { ...props, value: 15 }),
    h(HotkeyInput, { ...props, value: 'Ctrl+A' }),
    h(FileInput, { ...props, value: '', directory: true, defaultDirectory: 'config' }),
    h(Button, { disabled, icon: h('svg', { width: 16, height: 16 }) }, 'Save'),
    h('aside', null,
      h(Button, { size: 'sm' }, 'Save'),
      h(TextInput, { ...props, className: 'mp-control-sm', value: '15' }),
      h('textarea', { className: 'mp-input', rows: 3 }),
    ),
  ));
}

it.each(['normal', 'disabled', 'error'] as const)('uses standard controls for custom shop loops (%s)', state => {
  const html = controls(state);
  expect(html).toContain('mp-select-trigger');
  const inputs = html.match(/<input\b[^>]*>/g)!;
  expect(inputs).toHaveLength(5);
  for (const field of inputs) expect(field).toContain('mp-input');
  const input = inputs[0];
  expect(input).toContain(`value="${count}"`);
  expect(input.includes('disabled=""')).toBe(state === 'disabled');
  expect(input.includes('aria-invalid="true"')).toBe(state === 'error');
  expect(html.includes('role="alert"')).toBe(state === 'error');
  expect(html.match(/<button\b[^>]*class="mp-btn\b/g)).toHaveLength(2);
  expect(html).toContain('mp-control-sm');
});

// After pnpm build, set OBSYC_TEST_BROWSER to an Edge/Chromium executable and run
// pnpm exec vitest run tests/formControlHeight.test.ts. No browser driver is required.
const browser = process.env.OBSYC_TEST_BROWSER;
it.runIf(browser)('measures the built CSS across themes, states and zoom levels', () => {
  const dist = new URL('../dist/', import.meta.url);
  const index = readFileSync(new URL('index.html', dist), 'utf8');
  const styles = [...index.matchAll(/<link rel="stylesheet"[^>]*href="\/([^"]+)"/g)].map(match =>
    readFileSync(new URL(match[1], dist), 'utf8').replaceAll('url(/assets/', 'url(' + dist.href + 'assets/'),
  );
  expect(styles.length).toBeGreaterThan(0);
  const markup = controls('normal') + controls('disabled') + controls('error');
  const headers = [['Community market', 304], ['料理食谱', 194]].map(([title, width]) =>
    renderToStaticMarkup(h('div', { style: { width }, className: 'has-background-image' }, h(PageHeader, {
      title: String(title),
      navigation: h('button', { 'aria-haspopup': 'menu' }, 'More'),
      actions: h('button', { style: { width: 85 } }, 'Action'),
    }))),
  ).join('');
  const themes = (['light', 'dark'] as const).map(mode => {
    const variables: Record<string, string> = {};
    const style = { setProperty: (key: string, value: string) => { variables[key] = value; } };
    vi.stubGlobal('document', { documentElement: { style, classList: { toggle: () => {} } } });
    applyTheme(mode, 'quece');
    return { mode, variables };
  });
  const dir = mkdtempSync(join(tmpdir(), 'obsyc-controls-'));
  try {
    const page = join(dir, 'controls.html');
    writeFileSync(page, `<!doctype html><html lang="en"><meta charset="utf-8">
      <style>${styles.join('\n')} section { width: 420px; }</style><body>${markup}${headers}
      <script type="module">
      const root = document.documentElement;
      const failures = [];
      let checks = 0;
      await document.fonts.ready;
      for (const { mode, variables } of ${JSON.stringify(themes)}) {
        root.className = mode;
        root.style.colorScheme = mode;
        for (const [key, value] of Object.entries(variables)) root.style.setProperty(key, value);
        root.style.zoom = 1;
        for (const header of document.querySelectorAll('.mp-page-header')) {
          const nav = header.querySelector('.mp-page-header-nav').getBoundingClientRect();
          const button = header.querySelector('[aria-haspopup=menu]').getBoundingClientRect();
          if (nav.width < 44 || button.left < nav.left || button.right > nav.right || header.scrollWidth > header.clientWidth)
            failures.push([mode, 'clipped navigation', header.ariaLabel]);
          const reference = document.createElement('div');
          reference.style.background = 'var(--color-bg-elevated)';
          header.append(reference);
          if (getComputedStyle(header).backgroundColor !== getComputedStyle(reference).backgroundColor)
            failures.push([mode, 'transparent header']);
          reference.remove();
        }
        for (const zoom of [1, 1.25, 1.5, 1.75]) {
          root.style.zoom = zoom;
          for (const section of document.querySelectorAll('section')) {
            const context = [mode, zoom, section.dataset.state].join(' ');
            const fields = [...section.querySelectorAll('input, [role=combobox], .mp-btn, .mp-action')]
              .filter(el => !el.closest('aside'));
            const heights = fields.map(el => el.getBoundingClientRect().height);
            if (fields.length !== 9 || Math.max(...heights) - Math.min(...heights) > 1 ||
                Math.abs(heights[0] - 34 * zoom) > 1) failures.push([context, heights]);
            for (const el of fields) {
              const rect = el.getBoundingClientRect();
              if (!el.disabled) {
                el.focus({ preventScroll: true });
                if (document.activeElement !== el || el.getBoundingClientRect().height !== rect.height)
                  failures.push([context, 'focus', el.className]);
              }
              if (el.scrollHeight > el.clientHeight + 1) failures.push([context, 'clipping', el.className]);
              for (const child of el.querySelectorAll('svg, .truncate, .mp-action-label')) {
                const box = child.getBoundingClientRect();
                if (Math.abs(box.top + box.height / 2 - rect.top - rect.height / 2) > 1)
                  failures.push([context, 'centering', child.tagName]);
              }
            }
            const alert = section.querySelector('[role=alert]');
            if (section.dataset.state === 'error' && (!alert || alert.getBoundingClientRect().top <
                section.querySelector('input').getBoundingClientRect().bottom || alert.scrollWidth > alert.clientWidth))
              failures.push([context, 'error message']);
            for (const el of section.querySelectorAll('aside input, aside button')) {
              if (Math.abs(el.getBoundingClientRect().height - 30 * zoom) > 1) failures.push([context, 'compact']);
            }
            if (section.querySelector('textarea').getBoundingClientRect().height <= heights[0])
              failures.push([context, 'multiline']);
            checks++;
          }
        }
      }
      document.body.textContent = JSON.stringify({ checks, failures });
      </script></body></html>`);
    const output = execFileSync(browser!, [
      '--headless=new', '--disable-background-networking', '--no-first-run', '--virtual-time-budget=4000',
      '--user-data-dir=' + join(dir, 'profile'), '--dump-dom', pathToFileURL(page).href,
    ], { encoding: 'utf8', windowsHide: true, timeout: 20000, stdio: ['ignore', 'pipe', 'pipe'] });
    expect(JSON.parse(output.match(/<body[^>]*>([^<]+)<\/body>/)![1])).toEqual({ checks: 24, failures: [] });
  } finally {
    rmSync(dir, { recursive: true, force: true, maxRetries: 3 });
  }
}, 30000);
