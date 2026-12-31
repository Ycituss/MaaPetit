import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { Button } from '../src/components/ui/Button';
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

const read = (path: string) => readFileSync(new URL(path, import.meta.url), 'utf8');
const css = read('../src/obsyc.css');
const button = read('../src/components/ui/Button.tsx');
const toolbar = read('../src/features/tasks/toolbar/StartStopButton.tsx');
const workspace = read('../src/features/tasks/TasksPage.tsx');
const aggregator = read('../src/features/aggregator/AggregatorPage.tsx');
const stats = read('../src/features/statistics/TaskStatsPage.tsx');
const albumHeader = read('../src/features/photo-album/PhotoAlbumHeader.tsx');
const assist = read('../src/features/assist/ResidentAssistModal.tsx');

describe('shared header action contract', () => {
  it('keeps the compact label visually hidden while preserving its accessible name', () => {
    expect(css).toMatch(
      /@container\s+mp-viewport\s*\(max-width:\s*1079px\)\s*\{\s*\.mp-action-label-collapse\s*\{[^}]*position:\s*absolute;[^}]*width:\s*1px;[^}]*height:\s*1px;[^}]*overflow:\s*hidden;[^}]*clip:\s*rect\(0,\s*0,\s*0,\s*0\);[^}]*white-space:\s*nowrap;/s,
    );
    expect(button).toContain("collapseLabel && 'mp-action-label-collapse'");
    expect(button).not.toContain('display: none');
  });

  it('aligns action buttons and segmented outer boxes with regular and small fields', () => {
    const segmented = read('../src/components/ui/Segmented.tsx');
    expect(css).toMatch(/\.mp-btn, \.mp-input, \.mp-select-trigger\s*\{[^}]*height: var\(--mp-control-height\)/);
    expect(css).toMatch(/\.mp-action\s*\{[^}]*--mp-action-size: var\(--mp-control-height\);[^}]*height: var\(--mp-action-size\)/);
    expect(css).toMatch(/\.mp-action-sm\s*\{[^}]*--mp-action-size: var\(--mp-control-sm\)/);
    expect(css).toMatch(/\.mp-segmented-md\s*\{[^}]*--mp-segment-height: var\(--mp-control-height\)/);
    expect(css).toMatch(/\.mp-segmented\s*\{[^}]*--mp-segment-height: var\(--mp-control-sm\)/);
    expect(css).toContain('height: calc(var(--mp-segment-height) - 2 * var(--mp-segment-inset))');
    expect(segmented).toContain("size === 'md' && 'mp-segmented-md'");
    expect(segmented).not.toMatch(/!h-\d/);
  });

  it('keeps text visible without an icon and names icon-only actions', () => {
    const text = renderToStaticMarkup(createElement(Button, { collapseLabel: true }, 'Save'));
    expect(text).toContain('Save');
    expect(text).not.toContain('mp-action-label-collapse');
    const icon = renderToStaticMarkup(createElement(Button, {
      iconOnly: true, tooltip: 'Save', icon: createElement('svg'),
    }));
    expect(icon).toContain('aria-label="Save"');
  });

  it('keeps one square icon size and supplies tooltips from the shared primitive', () => {
    expect(css).toMatch(/\.mp-action-icon\s*\{[^}]*width:\s*var\(--mp-action-size\);[^}]*min-width:\s*var\(--mp-action-size\);/s);
    expect(button).toContain('data-mp-tooltip={tooltip}');
    expect(button).toContain('aria-label={ariaLabel}');
  });

  it('uses the same 1080px breakpoint for header actions and handbook progress details', () => {
    expect(css).toMatch(
      /@container\s+mp-viewport\s*\(min-width:\s*1080px\)\s*\{\s*\.mp-progress-summary-label\s*\{[^}]*display:\s*inline;[^}]*\}\s*\.mp-progress-summary-track\s*\{[^}]*display:\s*inline-block;[^}]*\}/s,
    );
    expect(css).not.toContain('@media (min-width: 960px)');
    expect(css).not.toContain('@media (max-width: 1023px)');
  });

  it('uses the shared Button for start/stop and keeps its label when collapsed', () => {
    expect(toolbar).toContain("import { Button } from '@/components/ui/Button'");
    expect(toolbar).toContain('collapseLabel={desktopHeaderMode}');
    expect(toolbar).toContain('tooltip={getButtonHint() ?? startStopLabel}');
    expect(toolbar).not.toContain('mp-header-action');
  });

  it('uses shared Button and menu primitives instead of page-specific header buttons', () => {
    expect(workspace).toContain('ariaLabel={t(\'redesign.nav.newInstance\')}');
    expect(aggregator).toContain("import { ActionMenu, type ActionMenuItem } from '@/components/ui/ActionMenu'");
    expect(aggregator).toContain('items={accountMenuItems}');
    expect(aggregator).toContain('className="aggregator-primary"');
    expect(albumHeader).toContain('items={sourceMenuItems}');
    expect(albumHeader).toContain('ariaLabel={exportLabel}');
    expect(albumHeader).toContain('label={menuLabel}');
    expect(albumHeader).toContain('directoryDisplayName(displayDir)');
    expect(albumHeader).toContain('onChange={onSourceChange}');
    expect(albumHeader).toContain('onChange={onSelectFolder}');
    expect(albumHeader).not.toContain('label={displayDir ||');
    expect(stats).toContain('items={headerMenuItems}');
    expect(assist).toContain('data-testid="resident-assist-docs-link"');
    expect(assist).toContain('ariaLabel={t(\'docs.tutorial\'');
  });

  it('removes the old parallel header action classes and old page button rule', () => {
    expect(css).not.toContain('.mp-header-action {');
    expect(css).not.toContain('.mp-header-icon-action {');
    expect(workspace).not.toContain('mp-ghost-icon');
    expect(aggregator).not.toContain('mp-header-action');
    expect(albumHeader).not.toContain('mp-header-action');
    expect(stats).not.toContain('mp-header-action');
    expect(assist).not.toContain('mp-header-action');
  });

  it('keeps workflows creation beside the tab rail and the recovery action in a menu', () => {
    const tabBarStart = workspace.lastIndexOf('id="tab-bar-area"');
    const addFlowAt = workspace.indexOf('ref={addFlowBtnRef}', tabBarStart);
    const button = workspace.slice(addFlowAt, addFlowAt + 500);
    expect(button).toContain('ref={addFlowBtnRef}');
    expect(button).toContain("ariaLabel={t('redesign.nav.newInstance')}");
    const menu = workspace.slice(
      workspace.indexOf('ref={addFlowMenuRef}'),
      workspace.indexOf('ref={quickPickMenuRef}'),
    );
    expect(menu).toContain("t('recentlyClosed.title')");
  });
});
