export type SettingsNavGroup = 'basic' | 'game' | 'connect' | 'system' | 'support';

export type SettingsNavIcon =
  | 'palette'
  | 'sliders'
  | 'layers'
  | 'monitor'
  | 'gamepad'
  | 'keyboard'
  | 'bell'
  | 'radio'
  | 'bot'
  | 'shield'
  | 'file-text'
  | 'archive'
  | 'globe'
  | 'refresh'
  | 'terminal'
  | 'gauge'
  | 'feedback'
  | 'info';

export interface TocItem {
  id: string;
  labelKey: string;
  group: SettingsNavGroup;
  icon: SettingsNavIcon;
}

const pages: TocItem[] = [
  { id: 'appearance', group: 'basic', labelKey: 'settings.nav.appearance', icon: 'palette' },
  { id: 'startup', group: 'basic', labelKey: 'settings.nav.startup', icon: 'sliders' },
  { id: 'overlays', group: 'game', labelKey: 'settings.nav.overlays', icon: 'layers' },
  { id: 'game-engine', group: 'game', labelKey: 'settings.nav.gameEngine', icon: 'monitor' },
  { id: 'task-runtime', group: 'game', labelKey: 'settings.nav.taskRuntime', icon: 'gamepad' },
  { id: 'hotkeys', group: 'game', labelKey: 'settings.nav.hotkeys', icon: 'keyboard' },
  { id: 'notification', group: 'connect', labelKey: 'settings.nav.notification', icon: 'bell' },
  { id: 'remote', group: 'connect', labelKey: 'settings.nav.remote', icon: 'radio' },
  { id: 'ai-assistant', group: 'connect', labelKey: 'settings.nav.aiAssistant', icon: 'bot' },
  { id: 'privacy', group: 'system', labelKey: 'settings.nav.privacy', icon: 'shield' },
  { id: 'logs', group: 'system', labelKey: 'settings.nav.logs', icon: 'file-text' },
  { id: 'backup', group: 'system', labelKey: 'settings.nav.backup', icon: 'archive' },
  { id: 'network', group: 'system', labelKey: 'settings.nav.network', icon: 'globe' },
  { id: 'update', group: 'system', labelKey: 'settings.nav.update', icon: 'refresh' },
  { id: 'benchmark', group: 'system', labelKey: 'settings.nav.benchmark', icon: 'gauge' },
  { id: 'debug', group: 'system', labelKey: 'settings.nav.debug', icon: 'terminal' },
  { id: 'feedback', group: 'support', labelKey: 'feedback.title', icon: 'feedback' },
  { id: 'about', group: 'support', labelKey: 'about.title', icon: 'info' },
];

/**
 * Desktop-only pages (`overlays`, `ai-assistant`) stay hidden in the LAN WebUI;
 * `privacy` is always shown because the UID cover setting can also be toggled from WebUI.
 */
export function settingsPages(desktop: boolean, updates: boolean) {
  return pages.filter(
    ({ id }) =>
      (desktop || (id !== 'overlays' && id !== 'ai-assistant')) &&
      (updates || id !== 'update'),
  );
}

type Target = { section: string; anchor?: string };

const legacy = new Map<string, Target>([
  ['general', { section: 'startup' }],
  ['aggregator', { section: 'network', anchor: 'card-aggregator-source' }],
  ['task-settings', { section: 'task-runtime' }],
  ['runtime-hotkeys', { section: 'task-runtime' }],
  ['hotkeys', { section: 'hotkeys', anchor: 'card-hotkeys' }],
  ['webserver', { section: 'remote' }],
  ['data-privacy', { section: 'privacy' }],
  ['storage', { section: 'logs' }],
]);

export function resolveSettingsTarget(raw: string): Target {
  const [id, anchor] = raw.split('#');
  const target = legacy.get(id) ?? { section: id };
  if (!anchor) return target;
  const card = anchor === 'aggregator' ? 'aggregator-source' : anchor;
  return { section: target.section, anchor: card.startsWith('card-') ? card : 'card-' + card };
}
