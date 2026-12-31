import { readFileSync } from 'node:fs';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  DOCS_SITE_ORIGIN,
  buildDocsUrl,
  getTaskDocsPath,
  openDocsPage,
} from '@/utils/docsLinks';

describe('docsLinks URL builder and contextual mapping', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('builds Chinese and English documentation URLs by locale', () => {
    expect(buildDocsUrl()).toBe(`${DOCS_SITE_ORIGIN}/docs/`);
    expect(buildDocsUrl('', 'zh-CN')).toBe(`${DOCS_SITE_ORIGIN}/docs/`);
    expect(buildDocsUrl('', 'zh-TW')).toBe(`${DOCS_SITE_ORIGIN}/docs/`);
    expect(buildDocsUrl('manual/features/cooking/', 'zh-CN')).toBe(
      `${DOCS_SITE_ORIGIN}/docs/manual/features/cooking/`,
    );

    expect(buildDocsUrl('', 'en-US')).toBe(`${DOCS_SITE_ORIGIN}/en/docs/`);
    expect(buildDocsUrl('manual/faq/', 'ja-JP')).toBe(`${DOCS_SITE_ORIGIN}/en/docs/manual/faq/`);
    expect(buildDocsUrl('manual/ai-assistant/', 'ko-KR')).toBe(
      `${DOCS_SITE_ORIGIN}/en/docs/manual/ai-assistant/`,
    );
    expect(buildDocsUrl('manual/features/fishing/', 'vi-VN')).toBe(
      `${DOCS_SITE_ORIGIN}/en/docs/manual/features/fishing/`,
    );
  });

  it('maps tasks to their matching tutorial sections', () => {
    for (const fishingTask of [
      'fishing_coastal',
      'fishing_inland_lake',
      'fishing_bazaar_bridge',
    ]) {
      expect(getTaskDocsPath(fishingTask), fishingTask).toBe('manual/features/fishing/');
    }

    for (const cookingTask of ['auto_cook', 'recipe_explore', 'shop_bulk_buy']) {
      expect(getTaskDocsPath(cookingTask), cookingTask).toBe('manual/features/cooking/');
    }

    expect(getTaskDocsPath('tree_chopping')).toBe('manual/features/tree-chopping/');

    for (const dailyTask of [
      'daily_routine',
      'crop_market_check',
      'galactic_bazaar_daily',
      'claim_mail',
      'claim_events',
      'npc_chat',
      'npc_visit',
      'star_visit',
      'redeem_codes',
      'open_meteors',
      'auto_navigate',
    ]) {
      expect(getTaskDocsPath(dailyTask), dailyTask).toBe('manual/features/daily/');
    }

    expect(getTaskDocsPath('auto_recovery')).toBe('manual/features/');
    expect(getTaskDocsPath('')).toBe('manual/features/');
  });

  it('opens resolved docs URLs via window.open outside Tauri', async () => {
    const openSpy = vi.fn();
    vi.stubGlobal('window', { open: openSpy });

    const url = await openDocsPage('manual/features/resident-assist/', 'en-US');
    expect(url).toBe('https://www.ycitus.cn/en/docs/manual/features/resident-assist/');
    expect(openSpy).toHaveBeenCalledWith(
      'https://www.ycitus.cn/en/docs/manual/features/resident-assist/',
      '_blank',
      'noopener,noreferrer',
    );
  });
});

describe('in-app docs center entry points wiring', () => {
  const read = (rel: string) => readFileSync(new URL(rel, import.meta.url), 'utf8');

  it('wires the docs center entry in the About section', () => {
    const sidebar = read('../src/components/shell/DesktopSidebar.tsx');
    expect(sidebar).not.toContain('data-testid="sidebar-docs-entry"');
    expect(sidebar).not.toContain('openDocsPage');

    const about = read('../src/features/settings/AboutSection.tsx');
    expect(about).toContain('data-testid="open-docs-from-about"');
    expect(about).toContain("buildDocsUrl('', language)");
  });

  it('wires contextual tutorial links in task detail, resident assist, AI assistant, and feedback', () => {
    const taskItem = read('../src/features/tasks/task-item/TaskDetailPanel.tsx');
    expect(taskItem).toContain('data-testid="task-detail-docs-link"');
    expect(taskItem).toContain('getTaskDocsPath(task.taskName)');

    const assist = read('../src/features/assist/ResidentAssistModal.tsx');
    expect(assist).toContain('data-testid="resident-assist-docs-link"');
    expect(assist).toContain("openDocsPage('manual/features/resident-assist/', language)");

    const aiAssistant = read('../src/features/settings/AiAssistantSection.tsx');
    expect(aiAssistant).toContain('data-testid="ai-assistant-docs-link"');
    expect(aiAssistant).toContain("openDocsPage('manual/ai-assistant/', language)");

    const feedback = read('../src/features/settings/FeedbackSection.tsx');
    expect(feedback).toContain('data-testid="feedback-faq-docs-link"');
    expect(feedback).toContain("openDocsPage('manual/faq/', language)");
  });
});
