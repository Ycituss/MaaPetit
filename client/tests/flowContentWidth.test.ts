import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

const css = readFileSync(new URL('../src/obsyc.css', import.meta.url), 'utf8');
const taskItem = readFileSync(new URL('../src/features/tasks/task-item/TaskDetailPanel.tsx', import.meta.url), 'utf8');
const addTaskPanel = readFileSync(new URL('../src/features/tasks/AddTaskPanel.tsx', import.meta.url), 'utf8');
const taskList = readFileSync(new URL('../src/features/tasks/TaskList.tsx', import.meta.url), 'utf8');
const logsPanel = readFileSync(new URL('../src/features/tasks/LogsPanel.tsx', import.meta.url), 'utf8');
const workspace = readFileSync(
  new URL('../src/features/tasks/TasksPage.tsx', import.meta.url),
  'utf8',
);

const classLines = (source: string) =>
  source.split('\n').filter((line) => line.includes('mp-flow-content'));

describe('workflow page wide-screen content limit', () => {
  it('caps the task detail and add-task content at 1280px and centers it', () => {
    expect(css).toMatch(
      /\.mp-flow-content\s*\{[^}]*width:\s*100%;[^}]*max-width:\s*1280px;[^}]*margin-inline:\s*auto;/s,
    );
  });

  it('keeps the cap outside @layer components so Tailwind utilities cannot win', () => {
    const layerEnd = css.indexOf('} /* end @layer components */');
    expect(layerEnd).toBeGreaterThan(0);
    expect(css.indexOf('.mp-flow-content {')).toBeGreaterThan(layerEnd);
  });

  it('caps the task detail content wrapper without touching the queue pane', () => {
    const lines = classLines(taskItem);
    expect(lines).toHaveLength(1);
    expect(lines[0]).toContain('flex flex-col gap-4 md:gap-5');
    expect(taskList).not.toContain('mp-flow-content');
  });

  it('caps the add-task content inside its padding, not the padded panel itself', () => {
    const lines = classLines(addTaskPanel);
    expect(lines).toHaveLength(1);
    expect(lines[0]).toContain('shrink-0 flex flex-col');
    // 内边距留在外层，1280px 才是可用内容宽度，才能与详情列左对齐。
    expect(addTaskPanel).toMatch(
      /id="add-task-panel"[\s\S]{0,120}className="flex-1 min-h-0 flex flex-col px-5[^"]*"/,
    );
  });

  it('keeps the detail column capped and the headers/panes/logs on the shared group', () => {
    expect(workspace).toContain('mp-flow-layout');
    expect(workspace).toContain('mp-flow-split-group');
    // 内容组上限固定，队列拖拽只在组内分配空间，不再通过 React 状态改写组宽。
    expect(workspace).not.toContain('--mp-flow-queue-width');
    expect(css).not.toContain('--mp-flow-queue-width');
    // 页头不能再带 !pr-4：Tailwind 工具类在 utilities 层，会盖掉组内缩进与窗口按钮避让。
    expect(workspace).not.toContain('!pr-4');
  });

  it('caps the queue+detail group, header and logs content only on the split desktop view', () => {
    expect(css).toMatch(
      /\.mp-flow-layout\s*>\s*\.mp-page-panes\s*\{[^}]*width:\s*100%;[^}]*max-width:\s*var\(--mp-flow-group-width\);[^}]*margin-inline:\s*auto;/s,
    );
    // 组宽固定为 1280px 内容列 + 默认队列 320px + 两侧内边距；不随队列拖拽或空实例变化。
    expect(css).toMatch(/--mp-flow-group-width:\s*calc\(1280px \+ 320px \+ 2 \* var\(--mp-flow-pane-pad\)\)/);
    expect(css).toMatch(
      /\.mp-page\.mp-page-split\.mp-flow-layout\s*>\s*\.mp-page-header\s*\{[^}]*padding-left:\s*max\([^}]*--mp-flow-group-width[^}]*\)[^;}]*;[^}]*padding-right:\s*max\([^}]*--mp-caption-space[^}]*\)[^;}]*;/s,
    );
    // 日志只收内边距，背景与滚动条保持全宽：不能再用 margin-left/width 裁剪抽屉本体。
    expect(css).toMatch(
      /\.mp-flow-split-group #logs-panel\s*>\s*:is\(\.mp-flow-logs-head, \.mp-flow-logs-body\)\s*\{[^}]*padding-left:\s*max\([^}]*--mp-flow-group-width[^}]*\)[^}]*padding-right:\s*max\(/s,
    );
    expect(css).not.toContain('--mp-flow-logs-left');
    expect(css).not.toMatch(/\.mp-flow-split-group #logs-panel[\s\S]{0,400}?margin-left:/);
    // 窄屏/单栏不套用日志与队列的横向偏移。
    expect(css).not.toContain('.mp-flow-layout #logs-panel');
  });

  it('tags only the drawer-mode logs header and body for the shared group cap', () => {
    expect(logsPanel).toContain('isMobile ? \'px-3\' : \'mp-flow-logs-head pl-[var(--mp-page-gutter)] pr-4\'');
    expect(logsPanel).toContain("drawerMode ? 'mp-flow-logs-body pl-[var(--mp-page-gutter)]' : 'pl-4'");
    expect(logsPanel.match(/mp-flow-logs-head/g)).toHaveLength(1);
    expect(logsPanel.match(/mp-flow-logs-body/g)).toHaveLength(1);
  });
});
