import { useCallback, type ReactNode } from 'react';
import { useTranslation } from 'react-i18next';
import { ExternalLink } from 'lucide-react';
import { openUrl } from '@tauri-apps/plugin-opener';

import { DialogFrame } from '@/components/ui/DialogFrame';
import { isTauri } from '@/utils/paths';

/**
 * 预填名称的创建页面；参数名是 GitHub 的固定英文标识，不随界面语言变化。
 *
 * 只预填 `name`，不预填 `contents=read`：读取公开仓库的 Release 属于公开只读
 * 范围，无需任何权限项，预填权限反而会让人误以为必须授权才能用。
 */
const CREATE_TOKEN_URL =
  'https://github.com/settings/personal-access-tokens/new?name=Obsyc-Update';

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="space-y-1.5">
      <h3 className="text-reading font-medium text-text-primary">{title}</h3>
      {children}
    </section>
  );
}

/**
 * GitHub Token 获取指南。
 *
 * 用弹窗而不是 HelpTip 悬浮层：步骤多、且需要可点击的外链，
 * 悬浮层在鼠标移向链接时会消失。
 */
export function GithubTokenGuideDialog({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  const { t } = useTranslation();

  const handleOpenCreatePage = useCallback((event: React.MouseEvent<HTMLAnchorElement>) => {
    if (!isTauri()) return;
    event.preventDefault();
    openUrl(CREATE_TOKEN_URL).catch(() => {
      /* 打开失败时保留 href，浏览器端仍可自行点击 */
    });
  }, []);

  const fineSteps = [1, 2, 3, 4, 5, 6].map((index) =>
    t(`mirrorChyan.githubTokenGuideFineStep${index}`),
  );
  const classicSteps = [1, 2, 3].map((index) =>
    t(`mirrorChyan.githubTokenGuideClassicStep${index}`),
  );
  const notes = [1, 2, 3, 4].map((index) => t(`mirrorChyan.githubTokenGuideNote${index}`));

  return (
    <DialogFrame
      open={open}
      onClose={onClose}
      title={t('mirrorChyan.githubTokenGuideTitle')}
      description={t('mirrorChyan.githubTokenGuideSubtitle')}
      width={560}
      closeLabel={t('common.close')}
      footer={
        <button type="button" onClick={onClose} className="mp-btn mp-btn-sm mp-btn-primary">
          {t('mirrorChyan.githubTokenGuideGotIt')}
        </button>
      }
    >
      <div className="space-y-4 text-xs leading-relaxed text-text-secondary">
        <Section title={t('mirrorChyan.githubTokenGuideWhyTitle')}>
          <p>{t('mirrorChyan.githubTokenGuideWhy')}</p>
        </Section>

        <Section title={t('mirrorChyan.githubTokenGuideFineTitle')}>
          <ol className="list-decimal space-y-1 pl-5">
            {fineSteps.map((step, index) => (
              <li key={`fine-${index}`}>{step}</li>
            ))}
          </ol>
          <a
            href={CREATE_TOKEN_URL}
            target="_blank"
            rel="noreferrer"
            onClick={handleOpenCreatePage}
            className="inline-flex items-center gap-1 text-accent underline underline-offset-2 hover:text-accent-hover"
          >
            {t('mirrorChyan.githubTokenGuideOpenLink')}
            <ExternalLink className="h-3 w-3 shrink-0" aria-hidden="true" />
          </a>
        </Section>

        <Section title={t('mirrorChyan.githubTokenGuideClassicTitle')}>
          <ol className="list-decimal space-y-1 pl-5">
            {classicSteps.map((step, index) => (
              <li key={`classic-${index}`}>{step}</li>
            ))}
          </ol>
        </Section>

        <Section title={t('mirrorChyan.githubTokenGuideNotesTitle')}>
          <ul className="list-disc space-y-1 pl-5">
            {notes.map((note, index) => (
              <li key={`note-${index}`}>{note}</li>
            ))}
          </ul>
        </Section>

        <p className="rounded-md border border-border bg-bg-canvas px-3 py-2">
          {t('mirrorChyan.githubTokenGuideWhereToPaste')}
        </p>
      </div>
    </DialogFrame>
  );
}
