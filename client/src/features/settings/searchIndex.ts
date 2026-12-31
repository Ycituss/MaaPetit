import { pinyin } from 'pinyin-pro';

export type SettingsIndex = Map<string, { page: string; entries: Entry[] }>;
export type Entry = { key: string; text: string };

function normalize(text: string) {
  return text.normalize('NFKC').toLowerCase().trim();
}

// Compile once per label. Never run the pinyin dictionary in an input event.
export function searchable(label: string) {
  const text = normalize(label);
  if (!/\p{Script=Han}/u.test(text)) return text;
  const syllables = pinyin(text, { toneType: 'none', type: 'array' });
  return [text, syllables.join(''), syllables.map(s => s[0]).join('')].join('\n');
}

const groupRows: Record<string, string[]> = {
  'settings.cards.screenPrivacy': ['TaskUidMask', 'settings.overlayAntiCapture', 'settings.debugOverlayAntiCapture'],
  'settings.cards.logsManagement': [
    'debug.storageLogs', 'debug.exportLogs', 'debug.clearLogFiles',
    'debug.logRetention', 'settings.autoClearLogsOnLaunch',
  ],
  'settings.cards.cacheCleanup': [
    'debug.storageCache', 'debug.clearCache',
  ],
  'settings.cards.displayAndCapture': ['settings.hdrCapture', 'settings.hdrBrightness', 'settings.win32CaptureCompatibility', 'settings.releaseWindowWhenIdle'],
  'settings.cards.downloadAcceleration': ['mirrorChyan.cdk', 'mirrorChyan.githubToken', 'extraSettings.customMirrorsTitle'],
  'settings.hotkeys': ['settings.hotkeysGlobal', 'settings.hotkeysStartTasks', 'settings.hotkeysStopTasks'],
  'settings.helpImproveSoftware': [
    'settings.helpImproveDiagnostics', 'settings.helpImproveUsageTelemetry', 'settings.helpImproveCoastalSamples',
  ],
  'notification.reportGroup': [
    'notificationReport.detailLevel', 'notificationReport.previewTitle', 'notification.qqFormat',
    'notificationReport.includeFishingStats', 'notification.fishing', 'notification.special',
    'radiantCatch.style', 'notificationReport.catchPreviewTitle', 'notification.intervals',
  ],
  'notification.botRemoteCardTitle': ['notification.botControl', 'notification.botCommands'],
};

export function filterSettings(index: SettingsIndex, query: string) {
  const words = normalize(query).split(/\s+/);
  const matches = new Map<string, Set<string>>();
  for (const [section, { page, entries }] of index) {
    const keys = new Set<string>();
    for (const { key, text } of entries) {
      const hit = (w: string) => text.includes(w);
      if (words.every(hit) || (words.length > 1 && words.some(hit) && words.every(w => hit(w) || page.includes(w)))) {
        keys.add(key);
      }
    }
    // Matching a heading must not reintroduce sibling rows that did not match.
    if (keys.size > 1) {
      for (const [heading, rows] of Object.entries(groupRows)) {
        if (keys.has(heading) && rows.some(row => keys.has(row))) keys.delete(heading);
      }
    }
    // A section-only match selects its whole page. Specific controls take priority.
    if (keys.size || words.every(w => page.includes(w))) matches.set(section, keys);
  }
  return matches;
}
