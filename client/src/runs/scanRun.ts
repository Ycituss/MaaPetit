/**
 * A scan that fills a record, like 「扫描背包」 and 「扫描喜好」. The host puts what was found into the record of the account whose
 * game it was, before anybody hears that the task has ended, whichever page is open or none
 * (`obsyc-account/src/scan_reports.rs`). A page only shows the log, and in the end what the host says of it.
 */
import type { Reading, Saved } from '@/records/reading';
import { createReportRun, inOneLine, reportReader, type ReportPage, type TaskReport } from './reportRun';
import { notifyToast } from '@/utils/notifyToast';

type ScanReport = TaskReport & Reading;

/** The section of the texts also has `saved`, `otherAccount`, `saveFailed`, `unsure` and, where the host can tell, `mismatch`
 *  and `unsaved`, with a text for each part that can be missing. */
interface ScanTask extends ReportPage {
  /** The name of the report. */
  report: string;
  /** A line about what else came of it, if anything did. */
  more?: (saved: Saved) => string | undefined;
}

export function createScanRun({ report: name, more, ...task }: ScanTask) {
  const { start, resume, stop, running, addLine, text } = createReportRun<ScanReport>({
    ...task, read: reportReader(name), foundFor: ({ kept }) => (kept?.outcome === 'saved' ? kept : null),
  });
  const why = { mismatch: 'mismatch', unsure: 'unsure', outdated: 'saveFailed', stopped: 'stopped', failed: 'saveFailed' } as const;

  /** That it is in the records of another account than the client had. It is said in one line with how it ended: a page may have room for one only, and a message shows no other */
  const elsewhere = (saved: Saved): string[] => (saved.in_use ? [] : [text('otherAccount')]);

  /** Returns what was saved, null when nothing was found. An error says why it, or a part of it, is not in the record. */
  const keptOf = ({ kept }: ScanReport): Saved | null => {
    if (kept?.outcome === 'nothing') return null;
    if (kept?.outcome !== 'saved') throw new Error(text(why[kept?.outcome ?? 'failed']));
    const line = more?.(kept);
    if (line) addLine(line);
    if (kept.unsaved.length) throw new Error(inOneLine([kept.unsaved.map((part) => text(`unsaved.${part}`)).join(' '), ...elsewhere(kept)]));
    return kept;
  };

  const succeeded = async (report: ScanReport): Promise<void> => {
    const kept = keptOf(report);
    if (!kept) throw new Error(text('failed'));
    const message = inOneLine([text('saved'), ...elsewhere(kept)]);
    addLine(message);
    notifyToast('success', message);
  };
  /** The last line of its log says why, and this where the part that was read is now. */
  const failed = async (report: ScanReport): Promise<string[]> => {
    const kept = keptOf(report);
    return kept ? elsewhere(kept) : [];
  };

  return {
    stop,
    running,
    /** `before` comes first, and has nothing to do with the game. */
    start: (params?: Record<string, unknown>, before?: () => Promise<unknown>): Promise<void> => start({ params, before, succeeded, failed }),
    resume: (): Promise<void> => resume(async (report) => {
      if (report.status === 'succeeded') await succeeded(report);
      else for (const line of await failed(report)) addLine(line);
    }),
  };
}
