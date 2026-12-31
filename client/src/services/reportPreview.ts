import { detectSystemLanguage } from '@/i18n';
import { reportPreview as render } from '@/notifications/reportPreview';

export { uiLanguage as catchPreviewLanguage } from '@/i18n';

// Match the two template families in obsyc_app::report, independently of UI translations.
export function reportLanguage(preference?: string) {
  const configured = preference?.trim();
  const locale = !configured || configured === 'system' ? detectSystemLanguage() : configured;
  return /^zh(?:[-_]|$)/i.test(locale) ? 'zh-CN' : 'en-US';
}

export function reportPreview(
  language: string | undefined,
  detailLevel: 'compact' | 'detailed',
  includeFishingStats: boolean,
  event: 'tree' | 'progress' | 'failure' = 'failure',
) {
  return render(reportLanguage(language), detailLevel, includeFishingStats, event);
}
