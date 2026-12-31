import { readFileSync } from 'node:fs';
import * as React from 'react';
import type { Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { HandbookLink } from '@/components/items/HandbookItem';
import { makeWorkbenchDom } from './stubs/workbenchDom';

vi.mock('@/components/items/HandbookItemIcon', () => ({ HandbookItemIcon: () => null }));

const read = (path: string) => readFileSync(new URL(path, import.meta.url), 'utf8');

describe('HandbookLink long label wrapping', () => {
  let dom: ReturnType<typeof makeWorkbenchDom>;
  let root: Root;

  beforeEach(async () => {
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

  it('wraps long localized gift names inside the button box instead of overflowing', async () => {
    await React.act(async () =>
      root.render(
        React.createElement(
          HandbookLink,
          { onClick: () => {} },
          'Mộc Nhân Rừng Đào Kiếm Hoàng ›',
        ),
      ),
    );
    dom.flushFrames();
    const button = dom.document.body.elements('button')[0];
    expect(button).toBeDefined();
    expect(button.className).toContain('mp-btn-wrap');
    expect(button.className).toContain('whitespace-normal');
    expect(button.className).toContain('h-auto');
    expect(button.className).toContain('max-w-full');
  });
});

describe('floating page-header window controls alignment', () => {
  it('aligns custom desktop window controls inside the floating header island when no banner is shown', () => {
    const titleBar = read('../src/components/TitleBar.tsx');
    const css = read('../src/obsyc.css');

    // Utility classes `right-0 top-0` must not override the @layer components floating alignment rule.
    expect(titleBar).toContain('className="mp-window-controls absolute z-30 flex"');
    expect(titleBar).not.toMatch(/mp-window-controls[^"]*\b(?:right-0|top-0)\b/);

    expect(css).toMatch(/\.mp-window-controls\s*\{[^}]*top:\s*0;[^}]*right:\s*0;/s);
    expect(css).toMatch(
      /\[data-window-platform\]\s+\.mp-window-controls:has\(\+\s*\.mp-shell-banners:empty\)\s*\{[^}]*top:\s*calc\(var\(--mp-shell-pad\)\s*\+\s*1px\);[^}]*right:\s*calc\(var\(--mp-shell-pad\)\s*\+\s*1px\);[^}]*height:\s*calc\(var\(--mp-header-height\)\s*-\s*2px\);/s,
    );
  });
});
