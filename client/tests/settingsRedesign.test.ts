import { readFileSync } from 'node:fs';
import manifest from '../../interface.json';
import { GameEngineSection } from '@/components/settings/game/GameEngineSection';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { it, expect, vi } from 'vitest';
import { resolveSettingsTarget, settingsPages } from '@/components/settings/navigation';
import { BotControlCard } from '@/components/settings/remote/BotControlCard';

import { TaskSettingsSection } from '@/components/settings/game/TaskSettingsSection';
import { TaskRuntimeSection } from '@/components/settings/game/TaskRuntimeSection';
import { HotkeysPageSection } from '@/components/settings/game/HotkeysPageSection';
import { PrivacySection } from '@/components/settings/system/PrivacySection';
import { SettingFilter } from '@/components/settings/settingFilter';
import dialogue from '../../options/GameKeys.json';
import pickup from '../../tasks/Exploration.json';

interface SettingsSource {
  setting?: { name: string; option: string[] }[];
  option?: Record<string, unknown>;
  global_option?: string[];
}

const sources: SettingsSource[] = manifest.import.map((file) =>
  JSON.parse(readFileSync(new URL(`../../${file}`, import.meta.url), 'utf8')),
);
const project = {
  setting: sources.flatMap((source) => source.setting ?? []),
  option: Object.assign({}, ...sources.map((source) => source.option)),
};

vi.mock('@/utils/paths', async (original) => ({
  ...await original<typeof import('@/utils/paths')>(),
  isTauri: () => platform.desktop,
}));
const platform = vi.hoisted(() => ({ desktop: false, backendOS: 'windows', controllerName: 'petit_windows' }));
vi.mock('@/components/OptionEditor', () => ({
  OptionEditor: ({ optionKey, globalScope }: { optionKey: string; globalScope: boolean }) =>
    globalScope ? createElement('span', { 'data-option': optionKey }) : null,
}));
const delivery = vi.hoisted(() => ({ enable: false, botCommands: false, botControl: false }));
vi.mock('@/stores/appStore', () => ({
  useAppStore: (select: (state: unknown) => unknown) => select({
    externalNotification: { delivery },
    activeInstanceId: 'current',
    instances: [{ id: 'current', controllerName: platform.controllerName }],
    backendOS: platform.backendOS,
    interfaceTranslations: {},
    projectInterface: project,
    fishingOverlay: { enabled: false, antiCapture: false },
    debugOverlay: { enabled: false, antiCapture: false },
    minimapSettings: { autoShow: false },
    helpImproveSoftware: false,
    helpImproveUsageTelemetry: false,
    helpImproveCoastalSamples: false,
    setFishingOverlay: () => {},
    setDebugOverlay: () => {},
    setHelpImproveSoftware: () => {},
    setHelpImproveUsageTelemetry: () => {},
    setHelpImproveCoastalSamples: () => {},
    setAllHelpImprove: () => {},
  }),
}));
vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }));

it.each([
  ['general', 'startup'],
  ['aggregator', 'network', 'card-aggregator-source'],
  ['task-settings', 'task-runtime'],
  ['runtime-hotkeys', 'task-runtime'],
  ['hotkeys', 'hotkeys', 'card-hotkeys'],
  ['webserver', 'remote'],
  ['ai-assistant', 'ai-assistant'],
  ['data-privacy', 'privacy'],
  ['storage', 'logs'],
  ['update', 'update'],
  ['feedback', 'feedback'],
  ['notification', 'notification'],
  ['remote#card-bot-control', 'remote', 'card-bot-control'],
  ['remote#bot-control', 'remote', 'card-bot-control'],
])('resolves %s', (raw, section, anchor) => {
  expect(resolveSettingsTarget(raw)).toEqual({ section, anchor });
});

it('keeps the grouped desktop and web navigation in display order', () => {
  const pages = settingsPages(true, true);
  expect(pages.map((p) => p.id)).toEqual([
    'appearance',
    'startup',
    'overlays',
    'game-engine',
    'task-runtime',
    'hotkeys',
    'notification',
    'remote',
    'ai-assistant',
    'privacy',
    'logs',
    'backup',
    'network',
    'update',
    'benchmark',
    'debug',
    'feedback',
    'about',
  ]);
  expect(pages.map((p) => p.group)).toEqual([
    'basic',
    'basic',
    'game',
    'game',
    'game',
    'game',
    'connect',
    'connect',
    'connect',
    'system',
    'system',
    'system',
    'system',
    'system',
    'system',
    'system',
    'support',
    'support',
  ]);
  expect(settingsPages(false, true)).toEqual(
    pages.filter((p) => p.id !== 'overlays' && p.id !== 'ai-assistant'),
  );
  // Privacy (including UID cover) stays visible in WebUI on every host.
  expect(settingsPages(false, true).some((p) => p.id === 'privacy')).toBe(true);
  expect(settingsPages(true, false)).toEqual(pages.filter((p) => p.id !== 'update'));
});

it.each([false, true])(
  'gates remote control only on bot commands with automatic delivery %s',
  (enable) => {
    delivery.enable = enable;
    delivery.botCommands = false;
    const html = renderToStaticMarkup(createElement(BotControlCard));
    const querySwitch = html.match(/<button[^>]*aria-label="notification\.botCommands"[^>]*>/)?.[0];
    const controlSwitch = html.match(
      /<button[^>]*aria-label="notification\.botControl"[^>]*>/,
    )?.[0];
    expect(querySwitch).toBeTruthy();
    expect(querySwitch).toContain('aria-checked="false"');
    expect(querySwitch).not.toContain('disabled=""');
    expect(controlSwitch).toBeTruthy();
    expect(controlSwitch).toContain('aria-checked="false"');
    expect(controlSwitch).toContain('disabled=""');
    delivery.botCommands = true;
    const enabled = renderToStaticMarkup(createElement(BotControlCard));
    expect(
      enabled.match(/<button[^>]*aria-label="notification\.botControl"[^>]*>/)?.[0],
    ).not.toContain('disabled=""');
  },
);

it.each([
  ['windows', 'petit_windows', true, false],
  ['linux', 'petit_linux_portal', false, false],
  ['macos', 'petit_macos', false, true],
])('renders platform-specific global settings for %s', (backendOS, controllerName, windows, host) => {
  Object.assign(platform, { backendOS, controllerName });
  const render = (...sectionNames: string[]) =>
    renderToStaticMarkup(createElement(TaskSettingsSection, { sectionNames }));
  const policy = render('task_behavior');
  expect(policy.includes('TaskKeepAwake')).toBe(windows);
  expect(policy).not.toContain('TaskUidMask');
  // The UID cover is a desktop overlay: it sits on the Overlays page, on Windows only.
  expect(render('uid_cover').includes('TaskUidMask')).toBe(windows);
  expect(policy).toContain('NetworkReconnect');
  expect(policy).not.toContain('GameDisplayProfile');
  expect(render('game_engine')).toContain('GameDisplayProfile');
  const mac = render('macos_host');
  if (host) expect(mac).toContain('MacOSHost');
  else expect(mac).toBe('');
});

vi.mock('@/components/settings/game/HotkeySection', () => ({ HotkeySection: () => null }));

it('splits game keys into Hotkeys and dialogue/pickup options into Task Runtime', () => {
  const runtimeHtml = renderToStaticMarkup(createElement(TaskRuntimeSection));
  const hotkeysHtml = renderToStaticMarkup(createElement(HotkeysPageSection));
  for (const key of dialogue.global_option) {
    if (key.startsWith('GameKey_')) {
      expect(hotkeysHtml).toContain(key);
      expect(runtimeHtml).not.toContain(key);
    } else {
      expect(runtimeHtml).toContain(key);
      expect(hotkeysHtml).not.toContain(key);
    }
  }
  for (const key of pickup.global_option) {
    expect(runtimeHtml).toContain(key);
  }
});

it('only offers WeChat setup on the desktop', () => {
  const render = () => renderToStaticMarkup(createElement(BotControlCard));
  platform.desktop = false;
  expect(render()).toContain('settings.nav.notification');
  expect(render()).not.toContain('notification.botRemoteBindLink');
  platform.desktop = true;
  expect(render()).toContain('notification.botRemoteBindLink');
});

it('places every imported settings group and global option exactly once on each supported platform', () => {
  const declared = sources.flatMap((source) => source.global_option ?? []);
  const grouped = project.setting.flatMap((section) => section.option);
  expect(grouped.sort()).toEqual([...new Set(declared)].sort());
  for (const backendOS of ['windows', 'macos', 'linux']) {
    Object.assign(platform, { backendOS, controllerName: `petit_${backendOS}` });
    // The Privacy page owns uid_cover alongside screen privacy controls.
    const html = [GameEngineSection, TaskRuntimeSection, HotkeysPageSection, PrivacySection]
      .map((page) => renderToStaticMarkup(createElement(page)))
      .join('');
    const expected = project.setting
      .filter((section) => section.name !== 'macos_host' || backendOS === 'macos')
      .flatMap((section) => section.option)
      .filter((key) => backendOS === 'windows' || !['TaskKeepAwake', 'TaskUidMask'].includes(key));
    const rendered = Array.from(html.matchAll(/data-option="([^"]+)"/g), (match) => match[1]);
    expect(rendered.sort(), backendOS).toEqual(expected.sort());
  }
});

it('lets the LAN WebUI change the UID cover in Privacy, and finds it only by its own words', () => {
  Object.assign(platform, { desktop: false, backendOS: 'windows', controllerName: 'petit_windows' });
  const render = (...matched: string[]) => renderToStaticMarkup(createElement(SettingFilter.Provider,
    { value: matched.length ? (...keys: string[]) => keys.some((key) => matched.includes(key)) : () => true },
    createElement(PrivacySection)));
  const html = render();
  expect(html).toContain('data-option="TaskUidMask"');
  expect(html).not.toContain('inert');
  // A search for the engine card no longer turns up the cover.
  expect(render('settings.cards.engineAndCompat')).not.toContain('TaskUidMask');
  expect(render('TaskUidMask')).toContain('TaskUidMask');
});

it('anchors the support navigation group to the bottom outside active search', () => {
  const source = readFileSync(
    new URL('../src/components/SettingsPage.tsx', import.meta.url),
    'utf8',
  );
  expect(source).toContain("const pinSupportBottom = !matches && index > 0 && item.group === 'support';");
  expect(source).toContain("pinSupportBottom ? 'mt-auto' : index > 0 && 'mt-1'");
});
