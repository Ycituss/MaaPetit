import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { PAGES } from '@/components/shell/pages';
import i18n from '@/i18n';

const read = (path: string) => readFileSync(new URL(path, import.meta.url), 'utf8');

const css = read('../src/obsyc.css');
const indexCss = read('../src/index.css');
const shellContext = read('../src/components/shell/ShellContext.tsx');
const sidebar = read('../src/components/shell/DesktopSidebar.tsx');

/**
 * Vitest runs in a plain Node environment without a layout engine, so the expanded rail is
 * verified by replaying the CSS cascade and the navigation row's width budget instead of faking
 * `scrollWidth`/`clientWidth`. Every geometry constant below is parsed from the shipped CSS or
 * re-asserted against the component source, so a future style change cannot silently invalidate
 * the arithmetic.
 */
const ROOT_FONT_PX = 16;
const VIEWPORTS = [768, 840, 959, 960, 1023, 1280] as const;
/** Tailwind spacing scale: one unit is 0.25rem. */
const TW_UNIT_PX = ROOT_FONT_PX / 4;

interface MediaBlock {
  start: number;
  end: number;
  conditions: { feature: 'min-width' | 'max-width'; value: number }[];
}

function mediaBlocks(source: string): MediaBlock[] {
  const blocks: MediaBlock[] = [];
  const pattern = /@(?:media|container\s+mp-viewport)\s*([^{]+)\{/g;
  let match: RegExpExecArray | null;
  while ((match = pattern.exec(source))) {
    const start = match.index + match[0].length;
    let depth = 1;
    let index = start;
    while (index < source.length && depth > 0) {
      if (source[index] === '{') depth += 1;
      else if (source[index] === '}') depth -= 1;
      index += 1;
    }
    blocks.push({
      start,
      end: index - 1,
      conditions: [...match[1].matchAll(/\((min|max)-width:\s*(\d+)px\)/g)].map(([, kind, value]) => ({
        feature: `${kind}-width` as 'min-width' | 'max-width',
        value: Number(value),
      })),
    });
  }
  return blocks;
}

const MEDIA_BLOCKS = mediaBlocks(css);

const blockMatches = (block: MediaBlock, viewport: number) =>
  block.conditions.every(({ feature, value }) =>
    feature === 'max-width' ? viewport <= value : viewport >= value,
  );

/** Every viewport media or mp-viewport container block, joined: the sheet splits tokens and layout rules. */
function mediaBody(maxWidth: number): string {
  const blocks = MEDIA_BLOCKS.filter(
    (candidate) =>
      candidate.conditions.length === 1
      && candidate.conditions[0].feature === 'max-width'
      && candidate.conditions[0].value === maxWidth,
  );
  if (blocks.length === 0) throw new Error(`missing viewport breakpoint (max-width: ${maxWidth}px)`);
  return blocks.map((block) => css.slice(block.start, block.end)).join('\n');
}

/** Every `--mp-sidebar-width` declaration with the media blocks that enclose it. */
function sidebarWidthDeclarations() {
  return [...css.matchAll(/--mp-sidebar-width:\s*(\d+)px/g)].map((match) => ({
    value: Number(match[1]),
    offset: match.index ?? 0,
    enclosing: MEDIA_BLOCKS.filter(
      (block) => (match.index ?? 0) > block.start && (match.index ?? 0) < block.end,
    ),
  }));
}

function resolvedSidebarWidth(viewport: number): number | undefined {
  let resolved: number | undefined;
  // Source order models the cascade: media queries add no specificity, so the last match wins.
  for (const declaration of sidebarWidthDeclarations()) {
    if (declaration.enclosing.every((block) => blockMatches(block, viewport))) {
      resolved = declaration.value;
    }
  }
  return resolved;
}

function remToken(source: string, name: string): number {
  const match = source.match(new RegExp(`--${name}:\\s*([\\d.]+)rem;`));
  if (!match) throw new Error(`missing rem token --${name}`);
  return Number(match[1]) * ROOT_FONT_PX;
}

/** Body of a single top-level rule, matched from the start of a line. */
function ruleBody(source: string, selector: string): string {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const match = new RegExp(`^${escaped} \\{`, 'm').exec(source);
  if (!match) throw new Error(`missing rule ${selector}`);
  const open = match.index + match[0].length - 1;
  let depth = 0;
  for (let index = open; index < source.length; index += 1) {
    if (source[index] === '{') depth += 1;
    else if (source[index] === '}') {
      depth -= 1;
      if (depth === 0) return source.slice(open + 1, index);
    }
  }
  throw new Error(`unbalanced rule ${selector}`);
}

const px = (body: string, pattern: RegExp) => {
  const match = body.match(pattern);
  if (!match) throw new Error(`missing ${pattern} in "${body.trim().slice(0, 40)}"`);
  return Number(match[1]);
};

// Row geometry, straight from the shipped stylesheet.
const navInlineMargin = (() => {
  const match = css.match(/width:\s*calc\(100cqw - ([\d.]+)rem\);/);
  if (!match) throw new Error('missing nav width rule');
  return Number(match[1]) * ROOT_FONT_PX;
})();
const rowBody = ruleBody(css, '.mp-nav-row');
const rowPaddingInline = px(rowBody, /padding-inline:\s*(\d+)px;/);
const rowGap = px(rowBody, /gap:\s*(\d+)px;/);
const fadeCap = px(css, /\.mp-nav-fade \{[^}]*max-width:\s*var\(--mp-nav-fade-open,\s*(\d+)px\)/s);

// Text metrics: navigation labels read at --text-reading, badges and keycaps at --text-body.
const labelFontSize = remToken(indexCss, 'text-reading');
const smallFontSize = remToken(indexCss, 'text-body');

const kbdBody = ruleBody(css, '.mp-kbd');
const statusKeyBody = ruleBody(css, '.mp-status-key');
const keycapBorder = px(kbdBody, /border:\s*(\d+)px solid/);
const keycapPaddingInline = Number(
  statusKeyBody.match(/padding-inline:\s*([\d.]+)rem;/)?.[1],
) * ROOT_FONT_PX;

const iconWidth = (() => {
  const match = sidebar.match(/const RAIL_ICON = 'w-\[(\d+)px\]/);
  if (!match) throw new Error('missing RAIL_ICON');
  return Number(match[1]);
})();

const DOT_SIZE = 1.5 * TW_UNIT_PX; // size-1.5 / w-1.5 h-1.5
const TRAILING_GAP = 1.5 * TW_UNIT_PX; // gap-1.5 on the resident-assist trailing span
const BADGE_PADDING_INLINE = 1.5 * TW_UNIT_PX; // px-1.5
const BADGE_GAP = 1 * TW_UNIT_PX; // gap-1 inside the running badge

/** CJK ideographs are full-width (1em); Latin and monospace fall back to 0.6em. */
function textWidth(text: string, fontSize: number): number {
  return [...text].reduce(
    (total, char) => total + (/[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef]/.test(char) ? fontSize : fontSize * 0.6),
    0,
  );
}

/** Horizontal space a navigation label may occupy before it would be truncated. */
function labelBudget(sidebarWidth: number): number {
  // nav > div is `calc(100cqw - 1.5rem)` wide; the row adds padding, then icon and gap.
  return sidebarWidth - navInlineMargin - 2 * rowPaddingInline - iconWidth - rowGap;
}

const keycapWidth = textWidth('F9', smallFontSize) + 2 * keycapPaddingInline + 2 * keycapBorder;
const assistTrailing = DOT_SIZE + TRAILING_GAP + keycapWidth;
const runningBadge =
  2 * BADGE_PADDING_INLINE + BADGE_GAP + DOT_SIZE + textWidth('运行中', smallFontSize) + 2 * keycapBorder;

const chinese = i18n.getFixedT('zh-CN');
const navLabels = Object.values(PAGES).map((page) => chinese('shortTitle' in page ? page.shortTitle : page.title));
const STANDALONE_LABELS = ['自动流', '设置', '展开侧边栏', '收起侧边栏'];

describe('expanded navigation rail width', () => {
  it('declares one expanded width and keeps it for every window size', () => {
    expect(sidebarWidthDeclarations()).toHaveLength(1);
    expect(resolvedSidebarWidth(1280)).toBe(196);
    for (const viewport of VIEWPORTS) {
      expect(resolvedSidebarWidth(viewport), `${viewport}px`).toBe(196);
    }
  });

  it('leaves the 959px and 1179px breakpoints to the queue and page gutters', () => {
    const narrow = mediaBody(959);
    const mid = mediaBody(1179);
    expect(narrow).not.toContain('--mp-sidebar-width');
    expect(mid).not.toContain('--mp-sidebar-width');
    expect(narrow).toContain('--mp-queue-width: 260px;');
    expect(mid).toContain('--mp-queue-width: 300px;');
    expect(narrow).toContain('--mp-page-gutter: 16px;');
    expect(mid).toContain('--mp-page-gutter: 20px;');
    expect(css).not.toContain('--mp-sidebar-width: 164px');
  });

  it('keeps automatic collapse on the width query so 1023px still lands on the icon rail', () => {
    expect(shellContext).toContain("export const NAV_AUTO_COLLAPSE_QUERY = '(max-width: 1079px)';");
    expect(shellContext).toContain('const autoCollapsed = useMediaQuery(NAV_AUTO_COLLAPSE_QUERY);');
    // The rail width stays a pure CSS token: no JS measurement decides the expanded width.
    expect(sidebar).toContain("? 'w-[var(--mp-sidebar-collapsed-width)]'");
    expect(sidebar).toContain(": 'w-[var(--mp-sidebar-width)]'");
    expect(sidebar).not.toMatch(/innerWidth|matchMedia|useMediaQuery/);
    expect(shellContext).not.toContain('--mp-sidebar-width');
  });

  it('fits every navigation label without relying on truncation', () => {
    expect(navLabels.length).toBeGreaterThanOrEqual(10);
    for (const label of STANDALONE_LABELS) expect(sidebar).toContain(label);
    for (const viewport of VIEWPORTS) {
      const budget = labelBudget(resolvedSidebarWidth(viewport)!);
      // The fade cap must not become the next truncation source.
      expect(fadeCap).toBeGreaterThanOrEqual(budget);
      for (const label of [...navLabels, ...STANDALONE_LABELS]) {
        expect(textWidth(label, labelFontSize), `${label} at ${viewport}px`).toBeLessThanOrEqual(budget);
      }
    }
  });

  it('keeps the resident-assist row whole with its status dot and F9 keycap', () => {
    // Pin the JSX that the geometry model assumes.
    expect(sidebar).toContain('className="mp-nav-fade flex shrink-0 items-center gap-1.5 text-xs"');
    expect(sidebar).toContain('<kbd className="mp-kbd mp-status-key max-w-12 truncate">{dialogueHotkey}</kbd>');
    expect(sidebar).toContain('className="size-1.5 rounded-full bg-success"');
    expect(statusKeyBody).toMatch(/padding-inline:\s*0\.375rem;/);
    expect(kbdBody).toMatch(/font-size:\s*var\(--text-body\);/);

    const needed = textWidth('常驻辅助', labelFontSize) + rowGap + assistTrailing;
    for (const viewport of VIEWPORTS) {
      const budget = labelBudget(resolvedSidebarWidth(viewport)!);
      expect(budget, `resident assist at ${viewport}px`).toBeGreaterThanOrEqual(needed);
    }
    // The removed 164px override is the regression this test guards: it could not fit the row.
    expect(labelBudget(164)).toBeLessThan(needed);
  });

  it('keeps the autoflow row whole while its running badge is mounted', () => {
    expect(sidebar).toContain(
      'inline-flex items-center gap-1 px-1.5 h-5 rounded-full bg-[var(--mp-accent-soft)] border border-[var(--mp-selected-border)]',
    );
    expect(sidebar).toContain('mp-nav-fade mp-nav-fade-badge shrink-0');
    // The badge caps its own fade width; that cap must still leave room for the badge itself.
    expect(px(css, /\.mp-nav-fade-badge \{[^}]*--mp-nav-fade-open:\s*(\d+)px;/s)).toBeGreaterThanOrEqual(runningBadge);

    const needed = textWidth('自动流', labelFontSize) + rowGap + runningBadge;
    for (const viewport of VIEWPORTS) {
      const budget = labelBudget(resolvedSidebarWidth(viewport)!);
      expect(budget, `autoflow badge at ${viewport}px`).toBeGreaterThanOrEqual(needed);
    }
    expect(labelBudget(164)).toBeLessThan(needed);
  });

  it('keeps the resident-assist row fully described for assistive tech', () => {
    // The trailing dot and keycap are decorative; the whole row stays one labelled control.
    expect(sidebar).toContain(
      "[label, t(assistEnabled ? 'redesign.status.on' : 'redesign.status.off'), dialogueHotkey].join(' · ')",
    );
    expect(sidebar).toContain('aria-label={assist ? description : undefined}');
    expect(sidebar).toContain('<span aria-hidden="true" className="size-1.5 rounded-full bg-success" />');
    expect(sidebar).toContain("const RAIL_LABEL = 'mp-nav-fade flex-1 min-w-0 truncate';");
    expect(css).toMatch(/\.mp-nav-row \{[^}]*overflow:\s*hidden;/s);
  });
});
