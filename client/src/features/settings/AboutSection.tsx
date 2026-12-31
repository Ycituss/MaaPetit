import { useSettingMatch } from './settingFilter';
import { useCallback, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { BookOpen, Loader2, ExternalLink, ScrollText, RefreshCw, ShieldAlert, ShieldCheck } from 'lucide-react';
import { useIntegrityStore, isIntegrityWarningStatus } from '@/stores/integrityStore';
import { getIntegrityBadgeLabel, getIntegrityWarningText } from '@/components/shell/IntegrityNotice';
import clsx from 'clsx';
import { openUrl } from '@tauri-apps/plugin-opener';

import { useAppStore } from '@/stores/appStore';
import { useShallow } from 'zustand/react/shallow';
import { ChangelogModal } from './ChangelogModal';
import { ManualWelcomeDialog } from '@/components/WelcomeDialog';
import { getInterfaceLangKey } from '@/i18n';
import { loggers } from '@/utils/logger';
import { isTauri } from '@/utils/paths';
import { buildDocsUrl } from '@/utils/docsLinks';
import {
  resolveContent,
  loadIconAsDataUrl,
  simpleMarkdownToHtml,
  resolveI18nText,
} from '@/services/contentResolver';

interface ResolvedContent {
  description: string;
  license: string;
  contact: string;
  iconPath: string | undefined;
}

export function AboutSection() {
  const show = useSettingMatch();
  const { t } = useTranslation();
  const integrityReport = useIntegrityStore((s) => s.report);
  const integrityLoading = useIntegrityStore((s) => s.loading);
  const integrityError = useIntegrityStore((s) => s.error);
  const recheckIntegrity = useIntegrityStore((s) => s.recheck);
  const { projectInterface, interfaceTranslations, basePath, language } = useAppStore(
    useShallow((state) => ({
      projectInterface: state.projectInterface,
      interfaceTranslations: state.interfaceTranslations,
      basePath: state.basePath,
      language: state.language,
    })),
  );

  const [resolvedContent, setResolvedContent] = useState<ResolvedContent>({
    description: '',
    license: '',
    contact: '',
    iconPath: undefined,
  });
  const [isLoading, setIsLoading] = useState(true);
  const [showChangelogModal, setShowChangelogModal] = useState(false);
  const closeChangelogModal = useCallback(() => setShowChangelogModal(false), []);
  const [showWelcomeDialog, setShowWelcomeDialog] = useState(false);
  const closeWelcomeDialog = useCallback(() => setShowWelcomeDialog(false), []);

  const langKey = getInterfaceLangKey(language);
  const translations = interfaceTranslations[langKey];

  const projectName =
    resolveI18nText(projectInterface?.label, translations) || projectInterface?.name || 'MXU';
  const officialRepositoryUrl = 'https://github.com/Ycituss/Obsyc';
  const repositoryUrl = projectInterface?.github || officialRepositoryUrl;
  const docsCenterUrl = buildDocsUrl('', language);
  //   const version = projectInterface?.version || '0.1.0';

  // 解析内容（支持文件路径、URL、国际化）
  useEffect(() => {
    if (!projectInterface) {
      setIsLoading(false);
      return;
    }

    let cancelled = false;
    const loadContent = async () => {
      setIsLoading(true);

      const options = { translations, basePath };

      const [description, license, contact, iconPath] = await Promise.all([
        resolveContent(projectInterface.description, options),
        resolveContent(projectInterface.license, options),
        resolveContent(projectInterface.contact, options),
        loadIconAsDataUrl(projectInterface.icon, basePath, translations),
      ]);

      if (cancelled) return;
      setResolvedContent({ description, license, contact, iconPath });
      setIsLoading(false);
    };

    void loadContent();
    return () => {
      cancelled = true;
    };
  }, [projectInterface, langKey, basePath, translations]);

  const handleOpenExternalLink = useCallback(
    (e: React.MouseEvent<HTMLAnchorElement>, url: string) => {
      if (!isTauri()) return;
      e.preventDefault();
      openUrl(url).catch((err) => {
        loggers.ui.error('Failed to open external URL in AboutSection:', err);
      });
    },
    [],
  );

  // 渲染 Markdown 内容
  const renderMarkdown = (content: string) => {
    if (!content) return null;
    return (
      <div
        className="text-sm text-text-secondary prose prose-sm max-w-none"
        dangerouslySetInnerHTML={{ __html: simpleMarkdownToHtml(content) }}
      />
    );
  };

  const version = projectInterface?.version;

  return (
    <section id="section-about" className="flex-1 flex flex-col gap-4">
      <h2 className="text-base font-bold text-text-primary">{t('about.title')}</h2>

      {/* 项目标识与快捷动作 */}
      <div hidden={!show('docs.center', 'changelog.viewButton', 'welcome.viewAgain', 'about.supportProject')} className="mp-card">
        <div className="px-6 py-5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-4 min-w-0">
            {resolvedContent.iconPath ? (
              <img
                src={resolvedContent.iconPath}
                alt={projectName}
                className="w-14 h-14 rounded-md object-contain shrink-0"
                onError={(e) => {
                  e.currentTarget.style.display = 'none';
                  e.currentTarget.nextElementSibling?.classList.remove('hidden');
                }}
              />
            ) : null}
            <div
              className={clsx(
                'w-14 h-14 rounded-md bg-accent flex items-center justify-center shrink-0',
                resolvedContent.iconPath && 'hidden',
              )}
            >
              <span className="text-2xl font-extrabold text-on-accent">
                {projectName.charAt(0).toUpperCase()}
              </span>
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h3 className="text-xl font-bold text-text-primary leading-6">{projectName}</h3>
                {version && (
                  <span className="mp-pill mp-pill-accent font-mono">
                    {version.startsWith('v') ? version : `v${version}`}
                  </span>
                )}
              </div>
              {resolvedContent.description && (
                <div className="mt-1 text-reading text-text-secondary">
                  {renderMarkdown(resolvedContent.description)}
                </div>
              )}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <a
              href={docsCenterUrl}
              target="_blank"
              rel="noopener noreferrer"
              data-testid="open-docs-from-about"
              data-mp-tooltip={t('docs.openCenterHint', '在浏览器中打开在线文档中心')}
              onClick={(event) => handleOpenExternalLink(event, docsCenterUrl)}
              className="mp-btn mp-btn-sm"
            >
              <BookOpen className="w-3.5 h-3.5" aria-hidden="true" />
              <span>{t('docs.center', '文档中心')}</span>
              <ExternalLink className="w-3 h-3 opacity-70" aria-hidden="true" />
            </a>
            <button
              type="button"
              data-testid="open-changelog-from-about"
              onClick={() => setShowChangelogModal(true)}
              className="mp-btn mp-btn-sm"
            >
              <ScrollText className="w-3.5 h-3.5" aria-hidden="true" />
              {t('changelog.viewButton')}
            </button>
            {projectInterface?.welcome && (
              <button
                type="button"
                onClick={() => setShowWelcomeDialog(true)}
                className="mp-btn mp-btn-sm"
              >
                {t('welcome.viewAgain')}
              </button>
            )}
            <a
              href={repositoryUrl}
              target="_blank"
              rel="noopener noreferrer"
              data-mp-tooltip={t('about.supportProjectHint', { projectName })}
              onClick={(event) => {
                if (isTauri()) {
                  event.preventDefault();
                  void openUrl(repositoryUrl).catch((error) => {
                    loggers.ui.error('打开项目仓库失败:', error);
                  });
                }
              }}
              className="mp-btn mp-btn-sm mp-btn-primary"
            >
              <span>{t('about.supportProject')}</span>
              <ExternalLink className="w-3.5 h-3.5" aria-hidden="true" />
            </a>
          </div>
        </div>
      </div>

      {/* 客户端完整性校验状态 */}
      <div hidden={!show()} className="rounded-md border border-border bg-bg-panel px-4 py-3 flex items-center justify-between gap-3 flex-wrap">
        <div className="flex items-center gap-2.5 min-w-0">
          {!integrityReport ? (
            integrityError && !integrityLoading ? (
              <ShieldAlert className="w-4 h-4 text-text-muted shrink-0" aria-hidden="true" />
            ) : (
              <Loader2 className="w-4 h-4 text-text-muted animate-spin shrink-0" aria-hidden="true" />
            )
          ) : isIntegrityWarningStatus(integrityReport.status) ? (
            <ShieldAlert className="w-4 h-4 text-warning shrink-0" aria-hidden="true" />
          ) : (
            <ShieldCheck className="w-4 h-4 text-success shrink-0" aria-hidden="true" />
          )}
          <div className="min-w-0">
            <div className="text-xs font-semibold text-text-primary">
              {integrityReport?.status === 'official_clean'
                ? t('integrity.status.officialClean')
                : integrityReport?.status === 'dev_build'
                  ? t('integrity.status.devBuild')
                  : integrityReport && isIntegrityWarningStatus(integrityReport.status)
                    ? getIntegrityBadgeLabel(t, integrityReport)
                    : integrityError && !integrityLoading
                      ? t('integrity.status.unavailable')
                      : t('integrity.status.checking')}
            </div>
            {integrityReport && isIntegrityWarningStatus(integrityReport.status) && (
              <div className="text-caption leading-4 text-text-secondary">
                {getIntegrityWarningText(t, integrityReport)}
              </div>
            )}
          </div>
        </div>
        <button
          type="button"
          disabled={integrityLoading}
          onClick={() => void recheckIntegrity()}
          className="mp-btn mp-btn-sm shrink-0"
        >
          <RefreshCw className={clsx('w-3.5 h-3.5', integrityLoading && 'animate-spin')} aria-hidden="true" />
          <span>{t('integrity.dialog.recheck')}</span>
        </button>
      </div>

      {/* 免费开源防骗声明（统一 1px 细边框，禁左侧 4px 粗彩条） */}
      <div hidden={!show('about.freeNoticeTitle')} className="rounded-md border border-error/25 bg-error/6 px-4 py-3.5 space-y-1.5">
        <div className="text-sm font-bold text-error">{t('about.freeNoticeTitle')}</div>
        <p className="text-reading leading-5 text-text-primary">{t('about.freeNoticeBody')}</p>
        <p className="text-xs leading-5 text-text-secondary">
          {t('about.freeNoticeChannels')}{' '}
          <a
            href={officialRepositoryUrl}
            target="_blank"
            rel="noopener noreferrer"
            onClick={(event) => {
              if (isTauri()) {
                event.preventDefault();
                void openUrl(officialRepositoryUrl).catch((error) => {
                  loggers.ui.error('打开项目仓库失败:', error);
                });
              }
            }}
            className="font-mono text-accent hover:underline break-all"
          >
            {officialRepositoryUrl}
          </a>
        </p>
        <p className="text-xs leading-5 text-text-muted">{t('about.freeNoticeMirrorNote')}</p>
      </div>

      {/* 联系方式与许可证（上下两行左对齐） */}
      {isLoading ? (
        <div className="mp-card py-6 flex items-center justify-center">
          <Loader2 className="w-5 h-5 animate-spin text-accent" />
        </div>
      ) : (
        (resolvedContent.contact || resolvedContent.license) && (
          <div hidden={!show('about.contact', 'about.license')} className="mp-card divide-y divide-border">
            {resolvedContent.contact && (
              <div hidden={!show('about.contact')} className="px-4 py-3 space-y-1">
                <div className="mp-set-row-label">{t('about.contact')}</div>
                <div className="text-xs leading-5 text-text-secondary">
                  {renderMarkdown(resolvedContent.contact)}
                </div>
              </div>
            )}

            {resolvedContent.license && (
              <div hidden={!show('about.license')} className="px-4 py-3 space-y-1">
                <div className="mp-set-row-label">{t('about.license')}</div>
                <div className="font-mono text-xs leading-5 text-text-secondary">
                  {renderMarkdown(resolvedContent.license)}
                </div>
              </div>
            )}
          </div>
        )
      )}

      {/* 底部居中声明（固定贴底） */}
      <footer hidden={!show()} className="mt-auto pt-4 border-t border-border text-center text-xs text-text-muted">
        Powered by{' '}
        <a
          href="https://obsycfw.xyz"
          target="_blank"
          rel="noopener noreferrer"
          onClick={(e) => handleOpenExternalLink(e, 'https://obsycfw.xyz')}
          className="text-accent font-medium hover:underline"
        >
          ObsycFramework
        </a>
        {' & '}
        <a
          href="https://github.com/MistEO/MXU"
          target="_blank"
          rel="noopener noreferrer"
          onClick={(e) => handleOpenExternalLink(e, 'https://github.com/MistEO/MXU')}
          className="text-accent font-medium hover:underline"
        >
          MXU
        </a>
      </footer>

      {showWelcomeDialog && projectInterface?.welcome && (
        <ManualWelcomeDialog onClose={closeWelcomeDialog} />
      )}
      {showChangelogModal && <ChangelogModal onClose={closeChangelogModal} />}
    </section>
  );
}
