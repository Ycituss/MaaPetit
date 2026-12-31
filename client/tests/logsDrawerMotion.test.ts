import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

const css = readFileSync(new URL('../src/obsyc.css', import.meta.url), 'utf8');
const logsPanel = readFileSync(new URL('../src/features/tasks/LogsPanel.tsx', import.meta.url), 'utf8');

describe('logs drawer expand/collapse motion', () => {
  it('interpolates the drawer height between the header and header plus body', () => {
    expect(css).toMatch(
      /\.mp-logs-drawer\s*\{[^}]*height:\s*calc\(2\.5rem \+ var\(--mp-logs-height, var\(--mp-log-height\)\) \+ 2px\);[^}]*transition:\s*height 260ms var\(--mp-ease\);/s,
    );
    expect(css).toMatch(/\.mp-logs-drawer\[data-open='false'\]\s*\{[^}]*height:\s*calc\(2\.5rem \+ 2px\);/s);
    // 正文保持完整高度，由抽屉 overflow 裁剪，动画中文字不重排。
    expect(css).toMatch(/\.mp-logs-drawer\s*>\s*\.mp-flow-logs-body\s*\{[^}]*flex-shrink:\s*0;/s);
  });

  it('drops the height transition while the resize handle is dragged', () => {
    expect(css).toMatch(/\.mp-logs-drawer:has\(> \.mp-resize-h:active\)\s*\{[^}]*transition:\s*none;/s);
  });

  it('keeps the drawer body mounted and hides it from interaction instead of display:none', () => {
    expect(logsPanel).not.toMatch(/drawerMode && !drawerOpen && 'hidden'/);
    expect(logsPanel).toContain('inert={drawerMode && !drawerOpen}');
    expect(logsPanel).toContain('data-open={drawerMode ? drawerOpen : undefined}');
    expect(logsPanel).toContain("'--mp-logs-height': `${drawerHeight}px`");
    expect(logsPanel).toContain("drawerMode && !isMobile && 'mp-logs-drawer'");
  });

  it('opts the clickable drawer header out of the shared press feedback', () => {
    // 40px 通栏条整体缩放/涟漪看起来像整条在抖，展开收起只靠高度过渡表达。
    expect(logsPanel).toContain('data-mp-no-press');
    expect(css).toMatch(
      /button:not\(:disabled\)[\s\S]{0,400}?:not\(\[data-mp-no-press\], \[data-mp-no-press\] \*\):active\s*\{[^}]*scale:\s*0\.98;/s,
    );
  });
});
