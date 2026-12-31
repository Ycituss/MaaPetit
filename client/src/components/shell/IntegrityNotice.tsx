import { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import type { TFunction } from 'i18next';
import { clsx } from 'clsx';
import { AlertTriangle, Check, Copy, ExternalLink, RefreshCw, ShieldAlert, X } from 'lucide-react';
import { DialogFrame } from '@/components/ui/DialogFrame';
import { isTauri } from '@/utils/paths';
import {
  formatIntegritySummary,
  isIntegrityBannerDismissed,
  isIntegrityWarningStatus,
  useIntegrityStore,
  type IntegrityReport,
} from '@/stores/integrityStore';

const OFFICIAL_RELEASES_URL = 'https://github.com/Ycituss/Obsyc/releases';

function openExternalUrl(url: string): void {
  if (!isTauri()) {
    window.open(url, '_blank', 'noopener,noreferrer');
    return;
  }
  import('@tauri-apps/plugin-opener')
    .then(({ openUrl }) => openUrl(url))
    .catch(() => {
      window.open(url, '_blank', 'noopener,noreferrer');
    });
}

export function getIntegrityBadgeLabel(t: TFunction, report: IntegrityReport): string {
  if (report.status === 'official_modified') {
    return t('integrity.badge.modified');
  }
  if (
    report.reason === 'manifest_missing' ||
    report.reason === 'signature_missing' ||
    report.reason === 'version_mismatch' ||
    report.reason === 'platform_mismatch' ||
    report.reason === 'io_error'
  ) {
    return t('integrity.badge.unverified');
  }
  return t('integrity.badge.unofficial');
}

export function getIntegrityWarningText(t: TFunction, report: IntegrityReport): string {
  if (report.status === 'official_modified') {
    return t('integrity.banner.modified', {
      modified: report.modifiedCount,
      missing: report.missingCount,
      extra: report.extraCount,
    });
  }
  if (report.reason === 'manifest_missing' || report.reason === 'signature_missing') {
    return t('integrity.banner.missingFiles');
  }
  if (report.reason === 'version_mismatch' || report.reason === 'platform_mismatch') {
    return t('integrity.banner.mismatch');
  }
  if (report.reason === 'io_error') {
    return t('integrity.banner.ioError');
  }
  return t('integrity.banner.unofficial');
}

function buildCopyableSummary(report: IntegrityReport): string {
  const lines = [
    `Integrity: ${formatIntegritySummary(report)}`,
    `Reason: ${report.reason}`,
    `Mode: ${report.mode}`,
    `Checked at: ${report.checkedAt}`,
  ];
  if (report.manifestVersion) lines.push(`Manifest version: ${report.manifestVersion}`);
  if (report.manifestCommit) lines.push(`Manifest commit: ${report.manifestCommit}`);
  const appendList = (label: string, total: number, files: string[]) => {
    if (total === 0 && files.length === 0) return;
    lines.push(`${label} (${total}):`);
    for (const file of files) lines.push(`  - ${file}`);
    if (total > files.length) lines.push(`  ... (${total - files.length} more)`);
  };
  appendList('Modified', report.modifiedCount, report.modifiedFiles);
  appendList('Missing', report.missingCount, report.missingFiles);
  appendList('Extra', report.extraCount, report.extraFiles);
  return lines.join('\n');
}

function FileListBlock({
  title,
  total,
  files,
  moreLabel,
}: {
  title: string;
  total: number;
  files: string[];
  moreLabel: (count: number) => string;
}) {
  if (total === 0 && files.length === 0) return null;
  return (
    <div className="space-y-1">
      <div className="text-xs font-semibold text-text-primary">
        {title} ({total})
      </div>
      <ul className="max-h-28 overflow-y-auto rounded-sm border border-border bg-bg-panel px-2.5 py-1.5 font-mono text-caption leading-5 text-text-secondary space-y-0.5">
        {files.map((file) => (
          <li key={file} className="break-all">
            {file}
          </li>
        ))}
        {total > files.length && (
          <li className="text-text-muted">{moreLabel(total - files.length)}</li>
        )}
      </ul>
    </div>
  );
}

function IntegrityDetailDialog({
  open,
  onClose,
  report,
}: {
  open: boolean;
  onClose: () => void;
  report: IntegrityReport;
}) {
  const { t } = useTranslation();
  const loading = useIntegrityStore((s) => s.loading);
  const recheck = useIntegrityStore((s) => s.recheck);
  const [copied, setCopied] = useState(false);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const isWarning = isIntegrityWarningStatus(report.status);
  const title =
    report.status === 'official_clean'
      ? t('integrity.status.officialClean')
      : report.status === 'dev_build'
        ? t('integrity.status.devBuild')
        : getIntegrityBadgeLabel(t, report);
  const description = isWarning ? getIntegrityWarningText(t, report) : undefined;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(buildCopyableSummary(report));
      setCopied(true);
      if (copyTimerRef.current !== null) {
        clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = setTimeout(() => {
        setCopied(false);
        copyTimerRef.current = null;
      }, 2000);
    } catch {
      // Clipboard API may be unavailable on non-HTTPS LAN origins.
    }
  };

  return (
    <DialogFrame
      open={open}
      onClose={onClose}
      width={520}
      testId="integrity-detail-dialog"
      title={title}
      description={description}
      closeLabel={t('common.close')}
      footer={
        <div className="flex w-full flex-wrap items-center justify-end gap-2">
          <button
            type="button"
            onClick={() => openExternalUrl(OFFICIAL_RELEASES_URL)}
            className="mp-btn mp-btn-sm mr-auto"
          >
            <span>{t('integrity.dialog.officialReleases')}</span>
            <ExternalLink className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
          <button type="button" onClick={handleCopy} className="mp-btn mp-btn-sm">
            {copied ? (
              <Check className="w-3.5 h-3.5 text-success" aria-hidden="true" />
            ) : (
              <Copy className="w-3.5 h-3.5" aria-hidden="true" />
            )}
            <span>{copied ? t('integrity.dialog.copied') : t('integrity.dialog.copySummary')}</span>
          </button>
          <button
            type="button"
            disabled={loading}
            onClick={() => void recheck()}
            className="mp-btn mp-btn-sm mp-btn-primary"
          >
            <RefreshCw className={clsx('w-3.5 h-3.5', loading && 'animate-spin')} aria-hidden="true" />
            <span>{t('integrity.dialog.recheck')}</span>
          </button>
        </div>
      }
    >
      <div className="space-y-3 text-xs text-text-secondary">
        <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 rounded-md border border-border bg-bg-panel px-3 py-2">
          <div>
            <span className="text-text-muted">{t('integrity.dialog.statusLabel')}: </span>
            <span className="font-mono text-text-primary">{report.status}</span>
          </div>
          <div>
            <span className="text-text-muted">{t('integrity.dialog.reasonLabel')}: </span>
            <span className="font-mono text-text-primary">{report.reason}</span>
          </div>
          {report.manifestVersion && (
            <div>
              <span className="text-text-muted">{t('integrity.dialog.manifestVersion')}: </span>
              <span className="font-mono text-text-primary">{report.manifestVersion}</span>
            </div>
          )}
          {report.manifestCommit && (
            <div>
              <span className="text-text-muted">{t('integrity.dialog.manifestCommit')}: </span>
              <span className="font-mono text-text-primary">{report.manifestCommit}</span>
            </div>
          )}
        </div>

        <FileListBlock
          title={t('integrity.dialog.modifiedFiles')}
          total={report.modifiedCount}
          files={report.modifiedFiles}
          moreLabel={(count) => t('integrity.dialog.moreFiles', { count })}
        />
        <FileListBlock
          title={t('integrity.dialog.missingFiles')}
          total={report.missingCount}
          files={report.missingFiles}
          moreLabel={(count) => t('integrity.dialog.moreFiles', { count })}
        />
        <FileListBlock
          title={t('integrity.dialog.extraFiles')}
          total={report.extraCount}
          files={report.extraFiles}
          moreLabel={(count) => t('integrity.dialog.moreFiles', { count })}
        />
      </div>
    </DialogFrame>
  );
}

/** Sidebar warning shown only for `unofficial_build` or `official_modified`. */
export function IntegrityBadge() {
  const { t } = useTranslation();
  const report = useIntegrityStore((s) => s.report);
  const [open, setOpen] = useState(false);

  const showPill = Boolean(report && isIntegrityWarningStatus(report.status));
  if (!report || (!showPill && !open)) {
    return null;
  }

  const label = getIntegrityBadgeLabel(t, report);

  return (
    <>
      {showPill && (
        <button
          type="button"
          data-testid="sidebar-integrity"
          aria-label={label}
          data-mp-tooltip={label}
          onClick={() => setOpen(true)}
          className="inline-flex size-8 items-center justify-center rounded-md text-warning hover:bg-warning/10"
        >
          <ShieldAlert className="size-4" aria-hidden="true" />
        </button>
      )}
      {open && <IntegrityDetailDialog open={open} onClose={() => setOpen(false)} report={report} />}
    </>
  );
}

export function useIntegrityBannerVisible(enabled = true): boolean {
  const report = useIntegrityStore((s) => s.report);
  const dismissedKey = useIntegrityStore((s) => s.dismissedKey);
  return Boolean(
    enabled &&
      report &&
      isIntegrityWarningStatus(report.status) &&
      !isIntegrityBannerDismissed(report, dismissedKey),
  );
}

/** Dismissible compact banner mounted inside the LogsPanel drawer header when ungated. */
export function IntegrityBanner() {
  const { t } = useTranslation();
  const report = useIntegrityStore((s) => s.report);
  const dismissedKey = useIntegrityStore((s) => s.dismissedKey);
  const dismissBanner = useIntegrityStore((s) => s.dismissBanner);
  const [detailOpen, setDetailOpen] = useState(false);

  const showBanner = Boolean(
    report && isIntegrityWarningStatus(report.status) && !isIntegrityBannerDismissed(report, dismissedKey),
  );
  if (!report || (!showBanner && !detailOpen)) {
    return null;
  }

  const warningText = getIntegrityWarningText(t, report);

  return (
    <>
      {showBanner && (
        <div
          role="status"
          data-testid="integrity-log-banner"
          className="min-w-0 max-w-full mr-auto overflow-hidden h-7 px-2.5 flex items-center gap-2 rounded-md border text-xs bg-[var(--mp-warn-btn-bg)] border-[var(--mp-warn-btn-border)] text-[var(--mp-warn-btn-text)]"
        >
          <div className="flex items-center gap-1.5 min-w-0">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span className="truncate leading-none" data-mp-tooltip={warningText}>
              {warningText}
            </span>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                setDetailOpen(true);
              }}
              className="shrink-0 whitespace-nowrap underline underline-offset-2 font-semibold hover:opacity-80 cursor-pointer"
            >
              {t('integrity.dialog.details')}
            </button>
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                dismissBanner();
              }}
              aria-label={t('common.close')}
              className="shrink-0 p-0.5 rounded hover:bg-black/10 dark:hover:bg-white/10 cursor-pointer"
            >
              <X className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </div>
        </div>
      )}
      {detailOpen && (
        <div className="contents" onClick={(e) => e.stopPropagation()}>
          <IntegrityDetailDialog open={detailOpen} onClose={() => setDetailOpen(false)} report={report} />
        </div>
      )}
    </>
  );
}

/** Mild amber support boundary notice shown in FeedbackSection and ExportLogsModal. */
export function IntegritySupportNotice() {
  const { t } = useTranslation();
  const report = useIntegrityStore((s) => s.report);
  const [detailOpen, setDetailOpen] = useState(false);

  const showNotice = Boolean(report && isIntegrityWarningStatus(report.status));
  if (!report || (!showNotice && !detailOpen)) {
    return null;
  }

  return (
    <>
      {showNotice && (
        <div
          data-testid="integrity-support-notice"
          className="rounded-md border border-warning/35 bg-warning/10 px-3.5 py-2.5 text-xs leading-5 text-text-primary flex items-start gap-2.5"
        >
          <AlertTriangle className="w-4 h-4 text-warning shrink-0 mt-0.5" aria-hidden="true" />
          <div className="min-w-0 flex-1 space-y-1">
            <p>{getIntegrityWarningText(t, report)}</p>
            <button
              type="button"
              onClick={() => setDetailOpen(true)}
              className="text-warning font-semibold hover:underline"
            >
              {t('integrity.dialog.details')}
            </button>
          </div>
        </div>
      )}
      {detailOpen && (
        <IntegrityDetailDialog open={detailOpen} onClose={() => setDetailOpen(false)} report={report} />
      )}
    </>
  );
}
