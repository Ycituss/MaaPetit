import { readFileSync } from 'node:fs';
import { describe, expect, it, vi } from 'vitest';
import { getIntegrityBadgeLabel, getIntegrityWarningText } from '@/components/shell/IntegrityNotice';
import * as hostClient from '@/utils/hostClient';
import { loggers } from '@/utils/logger';
import {
  dismissKeyFor,
  formatIntegritySummary,
  isIntegrityBannerDismissed,
  isIntegrityWarningStatus,
  resetIntegrityStoreForTests,
  useIntegrityStore,
  type IntegrityReport,
} from '@/stores/integrityStore';
import {
  buildClientConfigSnapshot,
  toExportClientContext,
} from '@/utils/diagnosticContext';
import { captureFeedback } from '@/utils/feedbackReport';

const sampleModified: IntegrityReport = {
  status: 'official_modified',
  reason: 'files_tampered',
  mode: 'fast',
  checkedAt: '2026-12-16T00:00:00Z',
  manifestVersion: '0.2.6-beta.7',
  manifestCommit: 'abc1234',
  modifiedCount: 2,
  missingCount: 0,
  extraCount: 1,
  modifiedFiles: ['tasks/daily.json', 'options/Runtime.json'],
  missingFiles: [],
  extraFiles: ['tasks/custom.json'],
};

const makeReport = (overrides: Partial<IntegrityReport>): IntegrityReport => ({
  ...sampleModified,
  ...overrides,
});

describe('integrity helpers and diagnostic pipeline', () => {
  it('formats privacy-safe summaries without exposing file paths', () => {
    const summary = formatIntegritySummary(sampleModified);
    expect(summary).toBe('official_modified (modified=2, missing=0, extra=1)');
    expect(summary).not.toContain('tasks/daily.json');

    expect(isIntegrityWarningStatus('official_modified')).toBe(true);
    expect(isIntegrityWarningStatus('unofficial_build')).toBe(true);
    expect(isIntegrityWarningStatus('official_clean')).toBe(false);
    expect(isIntegrityWarningStatus('dev_build')).toBe(false);
    expect(isIntegrityWarningStatus(null)).toBe(false);
  });

  it('includes integrity summary in snapshot and feedbackReport but excludes it from export summaryLines', () => {
    const summary = formatIntegritySummary(sampleModified);
    const snapshot = buildClientConfigSnapshot({
      projectVersion: '0.2.6-beta.7',
      clientVersion: '2.7.1-obsyc.29',
      integrityStatus: sampleModified.status,
      integritySummary: summary,
    });

    const exported = toExportClientContext(snapshot);
    expect(exported.summaryLines.some((line) => line.startsWith('integrity'))).toBe(false);

    const feedback = captureFeedback(
      {
        activeInstanceId: 'inst-1',
        instances: [{ id: 'inst-1', name: 'Default', selectedTasks: [] }],
        tasks: [],
        instanceLogs: {},
        instanceTaskRunStatus: {},
        externalNotification: { delivery: {}, configs: [] },
      } as never,
      snapshot,
    );
    expect(feedback.environment).toContain(`Integrity: ${summary}`);
  });

  it('tracks banner dismissal by status and reason and resets cleanly', () => {
    resetIntegrityStoreForTests();
    const first = makeReport({ status: 'unofficial_build', reason: 'manifest_missing' });
    const second = makeReport({ status: 'unofficial_build', reason: 'signature_invalid' });
    expect(dismissKeyFor(first)).not.toBe(dismissKeyFor(second));

    useIntegrityStore.setState({ report: first });
    expect(isIntegrityBannerDismissed(first, useIntegrityStore.getState().dismissedKey)).toBe(false);
    useIntegrityStore.getState().dismissBanner();
    expect(isIntegrityBannerDismissed(first, useIntegrityStore.getState().dismissedKey)).toBe(true);
    expect(isIntegrityBannerDismissed(second, useIntegrityStore.getState().dismissedKey)).toBe(false);
    resetIntegrityStoreForTests();
  });

  it('returns latest store report when refresh loses race to recheck and tracks error state', async () => {
    resetIntegrityStoreForTests();
    let resolveRefresh!: (value: IntegrityReport | null) => void;
    const refreshSpy = vi
      .spyOn(hostClient, 'apiGet')
      .mockImplementationOnce(
        () =>
          new Promise<IntegrityReport | null>((resolve) => {
            resolveRefresh = resolve;
          }),
      )
      .mockRejectedValueOnce(new Error('ipc offline'));
    const freshClean = makeReport({ status: 'official_clean', reason: 'ok', mode: 'full' });
    const recheckSpy = vi.spyOn(hostClient, 'apiPost').mockResolvedValueOnce(freshClean);

    try {
      const refreshPromise = useIntegrityStore.getState().refresh();
      const recheckResult = await useIntegrityStore.getState().recheck();
      expect(recheckResult).toEqual(freshClean);

      resolveRefresh(makeReport({ status: 'official_modified', mode: 'fast' }));
      const refreshResult = await refreshPromise;
      expect(refreshResult).toEqual(freshClean);
      expect(useIntegrityStore.getState().report).toEqual(freshClean);

      resetIntegrityStoreForTests();
      const failed = await useIntegrityStore.getState().refresh();
      expect(failed).toBeNull();
      expect(useIntegrityStore.getState().error).toBe(true);
    } finally {
      refreshSpy.mockRestore();
      recheckSpy.mockRestore();
      resetIntegrityStoreForTests();
    }
  });

  it('routes warning banner text by status and reason', () => {
    const calls: Array<[string, Record<string, unknown> | undefined]> = [];
    const t = ((key: string, params?: Record<string, unknown>) => {
      calls.push([key, params]);
      return key;
    }) as unknown as Parameters<typeof getIntegrityWarningText>[0];
    expect(getIntegrityWarningText(t, sampleModified)).toBe('integrity.banner.modified');
    expect(calls[0]).toEqual(['integrity.banner.modified', { modified: 2, missing: 0, extra: 1 }]);
    expect(getIntegrityWarningText(t, makeReport({ status: 'unofficial_build', reason: 'manifest_missing' }))).toBe(
      'integrity.banner.missingFiles',
    );
    expect(getIntegrityWarningText(t, makeReport({ status: 'unofficial_build', reason: 'signature_missing' }))).toBe(
      'integrity.banner.missingFiles',
    );
    expect(getIntegrityWarningText(t, makeReport({ status: 'unofficial_build', reason: 'version_mismatch' }))).toBe(
      'integrity.banner.mismatch',
    );
    expect(getIntegrityWarningText(t, makeReport({ status: 'unofficial_build', reason: 'platform_mismatch' }))).toBe(
      'integrity.banner.mismatch',
    );
    expect(getIntegrityWarningText(t, makeReport({ status: 'unofficial_build', reason: 'io_error' }))).toBe(
      'integrity.banner.ioError',
    );
    expect(getIntegrityWarningText(t, makeReport({ status: 'unofficial_build', reason: 'signature_invalid' }))).toBe(
      'integrity.banner.unofficial',
    );
    expect(getIntegrityBadgeLabel(t, sampleModified)).toBe('integrity.badge.modified');
    expect(getIntegrityBadgeLabel(t, makeReport({ status: 'unofficial_build', reason: 'manifest_missing' }))).toBe(
      'integrity.badge.unverified',
    );
    expect(getIntegrityBadgeLabel(t, makeReport({ status: 'unofficial_build', reason: 'io_error' }))).toBe(
      'integrity.badge.unverified',
    );
    expect(getIntegrityBadgeLabel(t, makeReport({ status: 'unofficial_build', reason: 'version_mismatch' }))).toBe(
      'integrity.badge.unverified',
    );
    expect(getIntegrityBadgeLabel(t, makeReport({ status: 'unofficial_build', reason: 'signature_invalid' }))).toBe(
      'integrity.badge.unofficial',
    );
    expect(getIntegrityBadgeLabel(t, makeReport({ status: 'unofficial_build', reason: 'manifest_corrupted' }))).toBe(
      'integrity.badge.unofficial',
    );
  });

  it('logs when integrity outcome changes from stage 1 clean to stage 2 modified without duplicating identical reports', async () => {
    resetIntegrityStoreForTests();
    const clean = makeReport({
      status: 'official_clean',
      reason: 'ok',
      mode: 'fast',
      modifiedCount: 0,
      missingCount: 0,
      extraCount: 0,
      modifiedFiles: [],
      missingFiles: [],
      extraFiles: [],
    });
    const modified = makeReport({
      status: 'official_modified',
      reason: 'files_tampered',
      mode: 'full',
      modifiedCount: 1,
      missingCount: 0,
      extraCount: 0,
    });
    const querySpy = vi
      .spyOn(hostClient, 'apiGet')
      .mockResolvedValueOnce(clean)
      .mockResolvedValueOnce(modified)
      .mockResolvedValueOnce(modified);
    const infoSpy = vi.spyOn(loggers.app, 'info').mockImplementation(() => {});
    const warnSpy = vi.spyOn(loggers.app, 'warn').mockImplementation(() => {});

    try {
      await useIntegrityStore.getState().refresh();
      await useIntegrityStore.getState().refresh();
      await useIntegrityStore.getState().refresh();
      expect(infoSpy).toHaveBeenCalledTimes(1);
      expect(warnSpy).toHaveBeenCalledTimes(1);
    } finally {
      querySpy.mockRestore();
      infoSpy.mockRestore();
      warnSpy.mockRestore();
      resetIntegrityStoreForTests();
    }
  });

  it('mounts IntegrityBanner inside the LogsPanel drawer header instead of App desktopTopBanner', () => {
    const appSource = readFileSync(new URL('../src/App.tsx', import.meta.url), 'utf8');
    const workspaceSource = readFileSync(
      new URL('../src/features/tasks/TasksPage.tsx', import.meta.url),
      'utf8',
    );
    const logsPanelSource = readFileSync(new URL('../src/features/tasks/LogsPanel.tsx', import.meta.url), 'utf8');
    const noticeSource = readFileSync(
      new URL('../src/components/shell/IntegrityNotice.tsx', import.meta.url),
      'utf8',
    );

    expect(appSource).not.toContain('<IntegrityBanner');
    expect(appSource).toContain('canShowIntegrityBanner={canShowIntegrityBanner}');
    expect(workspaceSource).toContain('canShowIntegrityBanner={canShowIntegrityBanner}');
    expect(logsPanelSource).toContain('{canShowIntegrityBanner && <IntegrityBanner />}');
    expect(logsPanelSource).toContain('!drawerOpen && !showIntegrityBanner && latestLog');
    expect(noticeSource).toContain('data-testid="integrity-log-banner"');
    expect(noticeSource).toContain('min-w-0 max-w-full mr-auto overflow-hidden');
    expect(noticeSource).toContain('e.stopPropagation()');
    expect(noticeSource).not.toContain('data-testid="integrity-top-banner"');
  });
});
