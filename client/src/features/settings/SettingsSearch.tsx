import { availableChannels } from '@/features/settings/notification/channelLabels';
import { useWinterSnowSeason } from '@/utils/winterSnow';
import { useEffect, useLayoutEffect, useMemo, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { SearchInput } from '@/components/ui/SearchInput';
import { getInterfaceLangKey } from '@/i18n';
import { useAppStore } from '@/stores/appStore';
import { useShallow } from 'zustand/react/shallow';
import { isTauri, isWindowsOS } from '@/utils/paths';
import { stripInlineRichText } from '@/utils/richText';
import { isDebugVersion } from '@/utils/version';
import type { TocItem } from './navigation';
import { filterSettings, searchable, type Entry, type SettingsIndex } from './searchIndex';

// Index labels without mounting every settings section
// (several of them start native requests or subscriptions on mount).
function settingsKeys(desktop: boolean, windows: boolean, inSeason: boolean): Record<string, string[]> {
  const { fishingOverlay, devMode, projectInterface } = useAppStore.getState();
  const debugBuild = import.meta.env.DEV || isDebugVersion(projectInterface?.version);
  const island = fishingOverlay.uiMode === 'dynamic-island';
  return {
    appearance: [
      'settings.theme', 'settings.accentColor', 'settings.backgroundImage',
      ...(inSeason ? ['settings.winterSnow'] : []),
      'settings.interfaceMotionEnabled',
      ...(desktop ? ['settings.uiScale'] : []),
    ],
    startup: [
      'settings.language', 'settings.multiAccountStats',
      ...(desktop ? ['settings.autoStart', 'settings.minimizeToTray', 'settings.resetWindowLayout'] : []),
      'settings.autoStartInstance', 'settings.autoRunOnLaunch',
      'settings.showOptionPreview', 'settings.confirmBeforeDelete',
    ],
    overlays: [
      'minimap.autoShowLabel',
      ...(windows ? ['settings.fishingOverlay'] : []),
      ...(windows && fishingOverlay.enabled ? [
        'settings.fishingOverlayUiMode', 'settings.fishingOverlayShowMode',
        'settings.fishingOverlayPlacementMode', 'settings.fishingOverlayPosition', 'settings.fishingOverlayClickThrough',
        ...(island ? ['settings.islandScene', 'settings.fishingIslandTheme', 'settings.fishingIslandCollapseMode',
          'settings.fishingIslandAutoExpand', 'settings.fishingIslandRareToast', 'settings.fishingIslandOpacity',
          ...(fishingOverlay.islandCollapseMode === 'auto-dot' ? ['settings.fishingIslandAutoCollapseSec'] : []),
        ] : ['settings.fishingOverlayDefaultState', 'settings.fishingOverlayOpacity']),
      ] : []),
    ],
    'game-engine': [
      'settings.cards.displayAndCapture', 'settings.cards.engineAndCompat', 'debug.tcpCompatMode',
      ...(windows ? ['settings.hdrCapture', 'settings.hdrBrightness', 'settings.win32CaptureCompatibility', 'settings.releaseWindowWhenIdle'] : []),
    ],
    'task-runtime': [],
    hotkeys: [
      'settings.hotkeys', 'settings.hotkeysStartTasks', 'settings.hotkeysStopTasks',
      'residentAssist.hotkeyToggleLabel', 'settings.hotkeysGlobal',
    ],
    notification: [
      'notification.enable', 'notification.sendWhenError', 'notification.sendWhenComplete',
      'notification.sendWhenStopped', 'notificationReport.includeFishingStats', 'notification.fishing',
      'notification.special', 'radiantCatch.style', 'notificationReport.catchPreviewTitle', 'notification.intervals',
      'notification.reportGroup', 'notificationReport.detailLevel', 'notificationReport.previewTitle',
      'notification.qqFormat', 'notification.addDestination', 'notification.historyTitle',
    ],
    remote: [
      'webserver.devices', 'notification.botRemoteCardTitle', 'notification.botCommands', 'notification.botControl',
      ...(desktop ? ['webserver.enabled', 'webserver.allowLanAccess', 'webserver.port', 'webserver.publicOrigin', 'webserver.address'] : []),
    ],
    'ai-assistant': [
      ...(desktop ? ['aiAssistantSection.title', 'aiAssistantSection.allowWrite'] : []),
    ],
    privacy: [
      ...(windows ? ['settings.cards.screenPrivacy'] : []),
      ...(desktop && windows ? ['settings.overlayAntiCapture', 'settings.debugOverlayAntiCapture'] : []),
      'settings.helpImproveSoftware',
      'settings.helpImproveDiagnostics', 'settings.helpImproveUsageTelemetry', 'settings.helpImproveCoastalSamples',
    ],
    logs: [
      'settings.cards.logsManagement', 'settings.cards.cacheCleanup', 'debug.storageLogs', 'debug.storageCache', 'debug.exportLogs',
      'debug.clearLogFiles', 'debug.clearCache', 'debug.logRetention', 'settings.autoClearLogsOnLaunch',
    ],
    backup: [
      'transfer.title', 'transfer.import', 'transfer.export', 'transfer.backup', 'transfer.restore',
    ],
    network: [
      'settings.aggregatorSource.title',
      ...(desktop && !debugBuild ? ['extraSettings.customMirrorsTitle'] : []),
      ...(!desktop || !debugBuild ? ['settings.cards.networkProxy',
        'proxy.url', 'settings.cards.downloadAcceleration', 'mirrorChyan.cdk', 'mirrorChyan.githubToken'] : []),
    ],
    update: [
      'changelog.viewButton',
      ...(desktop && !debugBuild ? ['silentUpdate.autoUpdate', 'mirrorChyan.checkUpdate'] : []),
      ...(!desktop || !debugBuild ? ['mirrorChyan.channel'] : []),
    ],
    benchmark: [
      'benchmark.description', 'benchmark.backend', 'benchmark.backendCpu',
      ...(windows ? ['benchmark.backendDirectML', 'benchmark.backendBoth', 'benchmark.deviceHint', 'benchmark.device'] : []),
      'benchmark.iterations', 'benchmark.warmup', 'benchmark.run', 'benchmark.pondPass', 'benchmark.coastalPass',
      'benchmark.comparison', 'benchmark.fallbackUnavailable', 'benchmark.disclaimer',
    ],
    debug: [
      'debug.devMode', 'debug.saveDraw', 'settings.cards.envDiagnostics',
      'debug.obsycfwVersion', 'debug.systemInfo',
      ...(desktop && windows ? ['debug.debugOverlayTitle', ...(devMode ? ['debug.videoPreview', 'debug.saveReplay'] : [])] : []),
    ],
    feedback: ['docs.faq', 'feedback.problem', 'feedback.steps', 'feedback.expected', 'feedback.preview', 'feedback.includeLogs'],
    about: ['docs.center', 'changelog.viewButton', 'welcome.viewAgain', 'about.supportProject',
      'about.freeNoticeTitle', 'about.contact', 'about.license'],
  };
}

function buildIndex(pages: TocItem[], t: (key: string) => string, inSeason: boolean) {
  const { backendOS, projectInterface, language, resolveI18nText, instances, activeInstanceId } = useAppStore.getState();
  const windows = isWindowsOS(backendOS);
  const desktop = isTauri();
  const labels = settingsKeys(desktop, windows, inSeason);
  const index: SettingsIndex = new Map();
  const controller = instances.find(i => i.id === activeInstanceId)?.controllerName ?? projectInterface?.controller[0]?.name;
  for (const { id: section, labelKey } of pages) {
    const entries: Entry[] = [];
    index.set(section, { page: searchable(t(labelKey)), entries });
    const add = (title: string, key: string, option?: string) => {
      if (!title || (!option && title === key) || title.includes('{{')) return;
      const aliases: string[] = [];
      if (key === 'settings.uiScale') aliases.push(t('settings.uiScalePresets'));
      if (key === 'settings.backgroundImage') {
        aliases.push(t('settings.matchWallpaper'), t('settings.backgroundBlur'), t('settings.backgroundOpacity'));
      }
      if (key === 'notification.addDestination') {
        for (const channel of availableChannels(t, desktop, windows)) aliases.push(channel.label, ...channel.aliases);
      }
      if (key === 'notification.qqFormat') aliases.push('QQ Markdown');
      if (key === 'debug.debugOverlayTitle') aliases.push(t('debug.island'), t('settings.fishingOverlayPlacementMode'));
      if (key === 'benchmark.description') aliases.push('benchmark', 'GPU', 'CPU', 'DirectML', '性能测试');
      if (key === 'webserver.enabled') aliases.push(t('webserver.title'));
      if (option) aliases.push(option);
      entries.push({ key, text: [title, ...aliases].map(searchable).join('\n') });
    };
    for (const key of labels[section] ?? []) add(t(key), key);
    if (section !== 'game-engine' && section !== 'task-runtime' && section !== 'hotkeys' && section !== 'privacy') continue;
    for (const group of projectInterface?.setting ?? []) {
      if (section === 'game-engine') {
        if (group.name !== 'game_engine' && !(group.name === 'macos_host' && controller === 'petit_macos')) continue;
      } else if (section === 'privacy') {
        if (group.name !== 'uid_cover') continue;
      } else if (section === 'hotkeys') {
        if (group.name !== 'game_keys') continue;
      } else {
        if (!['task_behavior', 'game_keys', 'pickup_assist', 'rhythm_assist'].includes(group.name)) continue;
      }
      for (const key of group.option ?? []) {
        if (section === 'hotkeys' && !key.startsWith('GameKey_')) continue;
        if (section === 'task-runtime' && group.name === 'game_keys' && key.startsWith('GameKey_')) continue;
        if (!windows && (key === 'TaskKeepAwake' || key === 'TaskUidMask')) continue;
        const def = projectInterface?.option?.[key];
        if (def) add(stripInlineRichText(resolveI18nText(def.label, getInterfaceLangKey(language)) || key), key, key);
      }
    }
  }
  return index;
}

export function useSettingsSearch(pages: TocItem[], query: string) {
  const { t } = useTranslation();
  const dependencies = useAppStore(useShallow(s => [
    s.backendOS, s.projectInterface, s.language, s.interfaceTranslations, s.devMode,
    s.fishingOverlay, s.instances.find(i => i.id === s.activeInstanceId)?.controllerName,
  ]));
  const inSeason = useWinterSnowSeason();
  const index = useMemo(() => buildIndex(pages, t, inSeason), [pages, t, dependencies, inSeason]);
  return useMemo(() => query.trim() ? filterSettings(index, query) : null, [index, query]);
}

// Paint matches without changing the DOM owned by the individual controls.
export function useSettingsHighlights(query: string) {
  const panes = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (!query || !panes.current || !globalThis.CSS?.highlights || typeof Highlight === 'undefined') return;
    const terms = query.normalize('NFKC').trim().split(/\s+/).filter(Boolean);
    if (!terms.length) return;
    const pattern = new RegExp(terms.sort((a, b) => b.length - a.length)
      .map(term => term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|'), 'giu');
    const highlight = new Highlight();
    const walker = document.createTreeWalker(panes.current, NodeFilter.SHOW_TEXT);
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      const text = node.nodeValue ?? '';
      for (const hit of text.matchAll(pattern)) {
        if (node.parentElement?.closest('[hidden], [aria-hidden="true"], textarea, .sr-only')) break;
        const range = new Range();
        range.setStart(node, hit.index);
        range.setEnd(node, hit.index + hit[0].length);
        highlight.add(range);
      }
    }
    CSS.highlights.set('settings-match', highlight);
    return () => { CSS.highlights.delete('settings-match'); };
  });
  return panes;
}

export function SettingsSearch({ value, onChange }: { value: string; onChange: (value: string) => void }) {
  const { t } = useTranslation();
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const focusSearch = (event: KeyboardEvent) => {
      if (!(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== 'f' || event.altKey || event.shiftKey) return;
      if (document.querySelector('[aria-modal="true"], dialog[open]')) return;
      event.preventDefault();
      input.current?.focus();
      input.current?.select();
    };
    window.addEventListener('keydown', focusSearch);
    return () => window.removeEventListener('keydown', focusSearch);
  }, []);

  return (
    <SearchInput
      ref={input}
      className="w-64 max-md:w-[min(40vw,14rem)]"
      value={value}
      onChange={onChange}
      placeholder={t('settings.searchPlaceholder')}
      clear={{ label: t('settings.clearSearch'), onClick: () => onChange('') }}
      onKeyDown={event => {
        if (event.key !== 'Escape' || event.nativeEvent.isComposing || !value) return;
        event.preventDefault();
        event.stopPropagation();
        onChange('');
      }}
    />
  );
}
