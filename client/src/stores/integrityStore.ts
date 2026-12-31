import { create } from 'zustand';
import { apiGet, apiPost, watchJournal } from '@/utils/hostClient';
import { loggers } from '@/utils/logger';

export type IntegrityStatus =
  | 'official_clean'
  | 'official_modified'
  | 'unofficial_build'
  | 'dev_build';

export type IntegrityReason =
  | 'ok'
  | 'dev_build'
  | 'manifest_missing'
  | 'signature_missing'
  | 'signature_invalid'
  | 'manifest_corrupted'
  | 'version_mismatch'
  | 'platform_mismatch'
  | 'files_tampered'
  | 'io_error';

export interface IntegrityReport {
  status: IntegrityStatus;
  reason: IntegrityReason;
  mode: 'fast' | 'full';
  checkedAt: string;
  manifestVersion: string | null;
  manifestCommit: string | null;
  modifiedCount: number;
  missingCount: number;
  extraCount: number;
  modifiedFiles: string[];
  missingFiles: string[];
  extraFiles: string[];
}

const DISMISS_STORAGE_KEY = 'obsyc.integrityBannerDismissed';

export function isIntegrityWarningStatus(status?: IntegrityStatus | null): boolean {
  return status === 'unofficial_build' || status === 'official_modified';
}

export function formatIntegritySummary(report: IntegrityReport): string {
  if (report.status === 'official_modified') {
    return `${report.status} (modified=${report.modifiedCount}, missing=${report.missingCount}, extra=${report.extraCount})`;
  }
  if (report.status === 'unofficial_build') {
    return `${report.status} (${report.reason})`;
  }
  return report.status;
}

export function dismissKeyFor(report: IntegrityReport | null): string | null {
  if (!report || !isIntegrityWarningStatus(report.status)) return null;
  return `${report.status}:${report.reason}:${report.manifestVersion ?? ''}:${report.modifiedCount}:${report.missingCount}:${report.extraCount}`;
}

export function isIntegrityBannerDismissed(
  report: IntegrityReport | null,
  dismissedKey: string | null,
): boolean {
  const key = dismissKeyFor(report);
  return !key || dismissedKey === key;
}

function readStoredDismissKey(): string | null {
  try {
    return typeof sessionStorage !== 'undefined' ? sessionStorage.getItem(DISMISS_STORAGE_KEY) : null;
  } catch {
    return null;
  }
}

function writeStoredDismissKey(key: string): void {
  try {
    if (typeof sessionStorage !== 'undefined') {
      sessionStorage.setItem(DISMISS_STORAGE_KEY, key);
    }
  } catch {
    // Restricted WebViews or private browsing may disallow sessionStorage.
  }
}

let lastLoggedSummary: string | null = null;
let inflightRefresh: Promise<IntegrityReport | null> | null = null;
let pendingRefresh = false;
let latestRequestSeq = 0;

function logReportIfChanged(report: IntegrityReport): void {
  const summary = formatIntegritySummary(report);
  if (summary === lastLoggedSummary) return;
  lastLoggedSummary = summary;
  if (isIntegrityWarningStatus(report.status)) {
    loggers.app.warn(`[Integrity] ${summary}`);
  } else {
    loggers.app.info(`[Integrity] ${summary}`);
  }
}

interface IntegrityStoreState {
  report: IntegrityReport | null;
  loading: boolean;
  error: boolean;
  dismissedKey: string | null;
  refresh: () => Promise<IntegrityReport | null>;
  recheck: () => Promise<IntegrityReport | null>;
  dismissBanner: () => void;
  initListener: () => () => void;
}

export const useIntegrityStore = create<IntegrityStoreState>((set, get) => ({
  report: null,
  loading: false,
  error: false,
  dismissedKey: readStoredDismissKey(),

  refresh: async () => {
    if (inflightRefresh) {
      pendingRefresh = true;
      return inflightRefresh;
    }
    const seq = ++latestRequestSeq;
    inflightRefresh = (async () => {
      try {
        const report = await apiGet<IntegrityReport | null>('/diagnostics/integrity');
        if (report && seq === latestRequestSeq) {
          logReportIfChanged(report);
          set({ report, error: false });
        }
        return get().report;
      } catch (error) {
        loggers.app.debug('Failed to query integrity status:', error);
        if (!get().report) {
          set({ error: true });
        }
        return get().report;
      } finally {
        inflightRefresh = null;
        if (pendingRefresh) {
          pendingRefresh = false;
          void get().refresh();
        }
      }
    })();
    return inflightRefresh;
  },

  recheck: async () => {
    if (get().loading) return get().report;
    set({ loading: true, error: false });
    try {
      const report = await apiPost<IntegrityReport>('/diagnostics/integrity/recheck');
      // Explicit Full recheck is authoritative; bump sequence on completion so any
      // earlier in-flight refresh (e.g. from Stage 2 startup event) cannot overwrite it.
      latestRequestSeq += 1;
      logReportIfChanged(report);
      set({ report, error: false });
      return report;
    } catch (error) {
      loggers.app.warn('Failed to recheck integrity:', error);
      if (!get().report) {
        set({ error: true });
      }
      return get().report;
    } finally {
      set({ loading: false });
    }
  },

  dismissBanner: () => {
    const key = dismissKeyFor(get().report);
    if (!key) return;
    writeStoredDismissKey(key);
    set({ dismissedKey: key });
  },

  initListener: () => watchJournal('integrity-changed', () => {
    void get().refresh();
  }),
}));

export function resetIntegrityStoreForTests(): void {
  lastLoggedSummary = null;
  inflightRefresh = null;
  pendingRefresh = false;
  latestRequestSeq = 0;
  useIntegrityStore.setState({ report: null, loading: false, error: false, dismissedKey: null });
}
