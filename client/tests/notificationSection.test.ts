import { availableChannels } from '@/features/settings/notification/channelLabels';
import { SettingFilter } from '@/features/settings/settingFilter';
import { useWeixinPanel } from '@/features/settings/notification/weixin/useWeixinPanel';
import i18n, { detectSystemLanguage } from '@/i18n';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { expect, it, vi } from 'vitest';
import { taskInterval, taskProgressSpec } from '@/notifications/taskInterval';
import { inspectChannel } from '@/notifications/channel';
import { reportPreview, catchPreviewLanguage } from '@/services/reportPreview';
import { NotificationSection } from '@/features/settings/NotificationSection';
import { WebhookAccess } from '@/features/settings/notification/WebhookAccess';
import { DeliveryReceipt, NotificationHistory } from '@/features/settings/notification/DeliveryReceipt';
import { QqMarkdownPreview } from '@/features/settings/notification/QqMarkdownPreview';
import { defaultExternalNotificationSettings } from '@/types/config';

const settings = vi.hoisted(() => ({
  desktop: true,
  body: '{}',
  tasks: false,
  webhook: false,
  restoredEmpty: false,
  duplicate: false,
  locked: false,
  special: undefined as boolean | undefined,
  markdown: false,
  qqSecret: '',
  detailLevel: 'detailed' as 'detailed' | 'compact',
  telegram: false,
  bark: false,
  serverchan: '' as '' | 'valid' | 'invalid',
}));

function patrol(id: string, minutes: string) {
  return {
    taskName: 'fishing_coastal', id,
    optionValues: {
      CoastalFishing_IntervalNotify: { type: 'switch', value: true },
      CoastalFishing_IntervalMinutes: { type: 'input', values: { minutes } },
    },
  };
}

vi.mock('@/utils/paths', async (importOriginal) => ({
  ...await importOriginal<typeof import('@/utils/paths')>(),
  isTauri: () => settings.desktop,
}));


vi.mock('@/stores/appStore', async () => {
  const { defaultExternalNotificationSettings } = await import('@/types/config');
  return {
    useAppStore: (select: (state: unknown) => unknown) => select({
      language: 'en-US',
      activeInstanceId: 'current',
      instances: settings.tasks ? [
        { id: 'other', selectedTasks: [patrol('other', '90')] },
        { id: 'current', selectedTasks: [
          patrol('first', '30'), patrol('second', '60'), patrol('invalid', '0'),
          { taskName: 'fishing_inland_lake', id: 'pond', optionValues: {} },
          { taskName: 'tree_chopping', id: 'tree1', customName: 'Grove', optionValues: {} },
          { taskName: 'tree_chopping', id: 'tree2', customName: 'Grove', optionValues: {
            TreeChopping_IntervalNotify: { type: 'switch', value: true },
          } },
          { taskName: 'fishing_bazaar_bridge', id: 'bazaar-old', optionValues: {} },
          { taskName: 'fishing_bazaar_bridge', id: 'bazaar-on', optionValues: {
            BazaarFishing_IntervalNotify: { type: 'switch', value: true },
            BazaarFishing_IntervalMinutes: { type: 'input', values: { minutes: '45' } },
          } },
          { taskName: 'six_fishing', id: 'six', optionValues: {
            SixFishing_IntervalNotify: { type: 'switch', value: true },
            SixFishing_IntervalMinutes: { type: 'input', values: { minutes: '15' } },
          } },
        ] },
      ] : [],
      lockedSecrets: settings.locked ? [{
        field: settings.markdown ? 'appSecret' : 'headers', reason: 'keyMissing',
        scope: { kind: 'externalNotification', channelId: settings.markdown ? 'sample' : 'second', index: settings.markdown ? 0 : 1 },
      }] : [],
      notificationDeliveryHistory: {
        generation: 0, manual: new Map(),
        latest: settings.webhook ? { at: 0, source: 'test', results: [] } : null,
      },
      externalNotification: {
        configs: settings.restoredEmpty ? [
          { id: 'constructor', type: 'customWebhook', url: '', headers: '', body: '{}' },
          { id: '__proto__', type: 'serverChanMax', sendKey: '' },
          { id: 'tg', type: 'telegram', enabled: false, botToken: '', chatId: '', messageThreadId: '' },
          { id: 'bk', type: 'bark', enabled: false, deviceKey: '', group: '', level: 'active' },
        ] : settings.telegram ? [{
          id: 'tg', type: 'telegram', enabled: false,
          botToken: '123456:synthetic-test-token-only', chatId: '-987654321', messageThreadId: '72819',
        }] : settings.bark ? [{
          id: 'bk', type: 'bark', enabled: false,
          deviceKey: 'SyntheticBarkDeviceKey22', group: 'PrivateGroup', level: 'timeSensitive',
        }] : settings.serverchan ? [{
          id: 'scm', type: 'serverChanMax',
          sendKey: settings.serverchan === 'valid' ? 'scx-475415-AbCdEfGhIjKlMnOpQrStUvWx' : 'bad-key',
        }] : settings.markdown ? [
          { id: 'sample', type: 'qqBot', appId: '123', appSecret: settings.qqSecret, userOpenid: 'receiver', format: 'markdown' },
        ] : settings.webhook ? ['first', 'second'].map((id) => ({
          id: settings.duplicate ? 'duplicate' : id, type: 'customWebhook', enabled: id === 'second',
          url: settings.desktop ? `https://user:private@example.org/private/${id}?token=private` : '', headers: '', body: settings.body,
        })) : [],
        delivery: { ...defaultExternalNotificationSettings.delivery, enable: !settings.desktop, sendOnRadiantCatch: settings.special, detailLevel: settings.detailLevel },
      },
    }),
  };
});

vi.mock('@/features/settings/notification/useNotificationHistory', () => ({
  useNotificationHistory: () => ({ status: 'legacy' }),
}));

it('explains local Webhook consent without displaying credentials or body', () => {
  const config = { id: 'sample', url: 'http://localhost/sensitive', headers: 'X-Key: sensitive', body: '"sensitive"' };
  const markup = renderToStaticMarkup(createElement(WebhookAccess, { config }));
  expect(markup).toContain(i18n.t('notification.lanAllow'));
  expect(markup).not.toContain('sensitive');
  const result = {
    status: 'failed' as const, safeErrorCode: 'private_webhook_denied', phase: 'validation' as const,
    totalSegments: null, acceptedSegments: 0,
  };
  const receipt = renderToStaticMarkup(createElement(DeliveryReceipt, { result }));
  expect(receipt).toContain(i18n.t('notification.lanDenied'));
});

function fishingToggle(markup: string): string | undefined {
  const label = i18n.t('notificationReport.includeFishingStats').replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return markup.match(new RegExp(`<button[^>]*aria-label="${label}"[^>]*>`))?.[0];
}

it('keeps paused channel tests beside their results after report options without exposing the URL', () => {
  settings.webhook = true;
  try {
    const markup = renderToStaticMarkup(createElement(NotificationSection));
    expect(markup).toContain('https://example.org');
    expect(markup).not.toContain('private');
    const webhook = i18n.t('notification.channelCustomWebhook');
    const automatic = i18n.t('notification.channelAutomatic');
    expect(markup).toContain(`aria-checked="false" aria-label="${webhook} #1 · ${automatic}"`);
    expect(markup).toContain(`aria-checked="true" aria-label="${webhook} #2 · ${automatic}"`);
    expect(markup).toContain(`>${i18n.t('notification.channelCustomWebhook')} #1</span>`);
    expect(markup).toContain(`>${i18n.t('notification.channelCustomWebhook')} #2</span>`);
    const ordered = [
      'notification.reportGroup',
      'notificationReport.detailLevel',
      'notificationReport.previewTitle',
      'notificationReport.includeFishingStats',
      'notification.special',
      'notification.channelAutomatic',
      'notification.sendTest',
      'notification.lastSend',
    ].map((key) => i18n.t(key).replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    expect(markup).toMatch(new RegExp(ordered.join('.*'), 's'));
  } finally {
    settings.webhook = false;
  }
});

it('keeps restored empty destinations editable without reopening their forms', () => {
  settings.restoredEmpty = true;
  try {
    const html = renderToStaticMarkup(createElement(NotificationSection));
    const cards = html.match(/<article[\s\S]*?<\/article>/g) ?? [];
    expect(cards).toHaveLength(4);
    for (const card of cards) {
      expect(card).toContain(i18n.t('notification.edit'));
      expect(card).toContain('aria-expanded="false"');
      expect(card).not.toMatch(/<input|<textarea/);
    }
  } finally {
    settings.restoredEmpty = false;
  }
});

it('groups report options before fishing in one card, including when searching by heading', () => {
  const html = renderToStaticMarkup(createElement(SettingFilter.Provider, {
    value: (...keys: string[]) => keys.includes('notification.reportGroup'),
  }, createElement(NotificationSection)));
  const title = i18n.t('notification.reportGroup');
  expect(html.split('>' + title + '</h3>')).toHaveLength(2);
  expect(html).not.toContain(i18n.t('notification.fishing'));
  const report = html.slice(html.indexOf('>' + title + '</h3>'));
  expect(report).toContain(i18n.t('notification.noTasks'));
  const body = report.slice(0, report.indexOf(i18n.t('notification.noTasks')));
  expect(body.match(/class="mp-card"/g)).toHaveLength(1);
  expect(body).toContain('id="notification-report-preview"');
  expect(body).toContain(i18n.t('notification.special'));
  expect(fishingToggle(body)).toBeDefined();
});

it('finds the special catch preview independently of the general preview', () => {
  const html = renderToStaticMarkup(createElement(SettingFilter.Provider, {
    value: (...keys: string[]) => keys.includes('notificationReport.catchPreviewTitle'),
  }, createElement(NotificationSection)));
  expect(html).toContain(i18n.t('notificationReport.catchPreviewTitle'));
  expect(html).not.toContain('id="notification-report-preview"');
});

function activeDetailLabel(markup: string): string | undefined {
  for (const key of ['notificationReport.detailCompact', 'notificationReport.detailDetailed'] as const) {
    const label = i18n.t(key);
    if (new RegExp(`aria-pressed="true"[^>]*>(?:<span[^>]*>)?${label}(?:</span>)?</button>`).test(markup)) return label;
  }
  return undefined;
}

it('keeps fishing statistics enabled in both detail modes', () => {
  expect(defaultExternalNotificationSettings.delivery.includeFishingStats).toBe(true);

  settings.detailLevel = 'compact';
  const compact = renderToStaticMarkup(createElement(NotificationSection));
  const compactToggle = fishingToggle(compact);
  expect(compactToggle).toBeDefined();
  expect(compactToggle).toContain('aria-checked="true"');
  expect(compactToggle).not.toContain('disabled=""');
  expect(activeDetailLabel(compact)).toBe(i18n.t('notificationReport.detailCompact'));
  const compactSample = reportPreview('en-US', 'compact', true, 'failure');
  expect(compact).toContain(compactSample.content);
  expect(compact).toContain('Claim Mailbox');
  expect(compact).toContain('Galactic Bazaar Bridge Auto-Fishing');
  expect(compact).not.toContain('Rainbow Trout');
  expect(compact).not.toContain('<select');
  expect(compact).not.toContain('type="checkbox"');
  expect(compact).not.toContain(i18n.t('notification.desktop.name'));
  expect(compact).toContain(i18n.t('notification.addDestination'));

  settings.detailLevel = 'detailed';
  const detailed = renderToStaticMarkup(createElement(NotificationSection));
  const detailedSample = reportPreview('en-US', 'detailed', true, 'failure');
  expect(detailed).toContain(detailedSample.title);
  expect(detailed).toContain('Claim Mailbox');
  expect(detailed).toContain('Galactic Bazaar Bridge Auto-Fishing');
  expect(detailed).toContain('Rainbow Trout');
  expect(detailed).not.toContain('金鳟');
  expect(detailed).not.toContain('未记录');
  expect(detailed).not.toContain('未识别渔获 0');
  expect(detailed).toContain(i18n.t('aggregator.priceSubscriptions.title'));
  const detailedToggle = fishingToggle(detailed);
  expect(detailedToggle).toBeDefined();
  expect(detailedToggle).toContain('aria-checked="true"');
  expect(detailedToggle).not.toContain('disabled=""');
  expect(activeDetailLabel(detailed)).toBe(i18n.t('notificationReport.detailDetailed'));
});

it('labels each preview outside its message border without changing the message body', () => {
  settings.detailLevel = 'detailed';
  const html = renderToStaticMarkup(createElement(NotificationSection));
  const cards = Array.from(html.matchAll(/<figcaption[^>]*>(.*?)<\/figcaption><div class="[^"]*\bborder\b[^"]*"><pre[^>]*>(.*?)<\/pre>/gs));
  expect(cards.map(card => card[1])).toEqual([
    i18n.t('notificationReport.intervalPreview'),
    i18n.t('notificationReport.treePreview'),
    i18n.t('notificationReport.endPreview'),
  ]);
  expect(cards[0][2]).toContain(reportPreview('en-US', 'detailed', true, 'progress').title);
  expect(cards[1][2]).toContain(reportPreview('en-US', 'detailed', true, 'tree').content);
  expect(cards[1][2]).toContain('47');
  expect(cards[2][2]).toContain(reportPreview('en-US', 'detailed', true, 'failure').title);
  for (const card of cards) expect(card[2]).not.toContain('notificationReport.');
});

it('marks the chosen QQ format and shows its experimental preview', () => {
  settings.markdown = true;
  try {
    const markup = renderToStaticMarkup(createElement(NotificationSection));
    expect(markup).toMatch(/aria-pressed="true"[^>]*>Markdown</);
    expect(markup).not.toContain('Markdown (β)');
    expect(markup).toContain(i18n.t('notification.qqMarkdownHint'));
    expect(markup).toContain('QQ Markdown');
    expect(markup).toContain('Webhook JSON');
    expect(markup.match(/<pre /g)).toHaveLength(3);
  } finally {
    settings.markdown = false;
  }
});

it('exposes the offline lab only in explicit validation builds', () => {
  try {
    for (const flag of [undefined, '0', '1']) {
      vi.stubEnv('VITE_CLAWBOT_LAB', flag);
      const markup = renderToStaticMarkup(createElement(NotificationSection));
      expect(markup).toContain('aria-haspopup="menu"');
      expect(markup).toContain(i18n.t('notification.addDestination'));
      function OptionLabel() {
        return useWeixinPanel({ title: '', content: '' }).add?.label;
      }
      const label = renderToStaticMarkup(createElement(OptionLabel));
      expect(label).toBe(i18n.t(flag === '1' ? 'chrome.clawbot.offlineTrigger' : 'notification.wxName'));
      expect(markup).not.toContain(i18n.t('chrome.clawbot.testSend'));
    }
  } finally {
    vi.unstubAllEnvs();
  }
});

it.each([undefined, true, false])('shows the legacy special catch preference %s independently of the master switch', value => {
  settings.special = value;
  try {
    const markup = renderToStaticMarkup(createElement(NotificationSection));
    const special = i18n.t('notification.special').replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const toggle = markup.match(new RegExp(`<button[^>]*aria-label="${special}"[^>]*>`))?.[0];
    expect(toggle).toContain(`aria-checked="${value !== false}"`);
    expect(toggle).not.toContain('disabled');
    expect(markup).toContain(i18n.t('notification.noTasks'));
    expect(markup).toContain(i18n.t('notification.addWarning'));
  } finally {
    settings.special = undefined;
  }
});

it('hides all fields and disables testing when only the headers are locked', () => {
  settings.webhook = settings.locked = true;
  try {
    const markup = renderToStaticMarkup(createElement(NotificationSection));
    const [first, locked] = markup.match(/<article.*?<\/article>/gs)!;
    expect(first).toContain('https://example.org');
    expect(locked).toContain(i18n.t('notification.lockedChannelSummary'));
    expect(locked).not.toMatch(/example.org|private|<input|<textarea/);
    expect(locked.match(/<button[^>]+>/g)?.every(button => button.includes('disabled'))).toBe(true);
    expect(markup).not.toContain(i18n.t('notification.addWarning'));
  } finally {
    settings.webhook = settings.locked = false;
  }
});

it('lists each interval in the current profile, including disabled and invalid values', () => {
  settings.tasks = true;
  try {
    const markup = renderToStaticMarkup(createElement(NotificationSection));
    const every = (minutes: number) => i18n.t('notification.every', { minutes }).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const coastal = i18n.t('notification.coastal');
    const lake = i18n.t('notification.inland_lake');
    const tree = i18n.t('notification.tree_chopping');
    const bazaar = i18n.t('notification.bazaar_bridge');
    const six = i18n.t('notification.six_ponds');
    expect(six).not.toBe('notification.six_ponds');
    expect(markup).toMatch(new RegExp(`${six} #1.*${every(15)}`, 's'));
    const invalid = i18n.t('notification.invalid').replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const off = i18n.t('notification.off');
    expect(markup).toMatch(new RegExp(
      `${coastal} #1.*${every(30)}.*${coastal} #2.*${every(60)}.*${coastal} #3.*${invalid}.*${lake} #1.*${off}.*${tree} #1 · Grove.*${off}.*${tree} #2 · Grove.*${every(30)}.*${bazaar} #1.*${off}.*${bazaar} #2.*${every(45)}`,
      's',
    ));
    expect(markup).not.toContain(i18n.t('notification.every', { minutes: 90 }));
  } finally {
    settings.tasks = false;
  }
});

it('does not infer missing credentials or expose desktop-only links on the web', () => {
  settings.desktop = false;
  settings.webhook = true;
  try {
    const markup = renderToStaticMarkup(createElement(NotificationSection));
    expect(markup).toContain(i18n.t('notification.channelsTitle', { count: 2 }));
    expect(markup).not.toContain(i18n.t('notification.desktop.name'));
    expect(markup).toContain(i18n.t('notification.desktopStatus'));
    expect(markup).toContain(i18n.t('notification.channelAutomatic'));
    for (const key of ['missing', 'noTargets', 'receivers', 'manage', 'sendTest', 'setup'] as const) {
      expect(markup).not.toContain(i18n.t(`notification.${key}`));
    }
  } finally {
    settings.desktop = true;
    settings.webhook = false;
  }
});

it('matches the host language fallback and omits disabled statistics', () => {
  for (const event of ['progress', 'tree', 'failure'] as const) {
    for (const locale of ['ja-JP', 'ko-KR', 'vi-VN', 'unsupported']) {
      expect(reportPreview(locale, 'detailed', false, event)).toEqual(
        reportPreview('en-US', 'detailed', false, event),
      );
    }
    expect(reportPreview('zh-TW', 'detailed', true, event)).toEqual(
      reportPreview('zh-CN', 'detailed', true, event),
    );
  }

  expect(reportPreview('zh-CN', 'compact', false).content).toBe(
    '09:00–09:35 · 约 35 分钟\n✗ 失败：#2 领取飞件箱\n✓ 成功 1/2：#1 星空街市绕桥自动钓鱼\n\nObsyc 敬上',
  );
  expect(reportPreview('en-US', 'compact', false).content).toBe(
    '09:00–09:35 · about 35 min\n✗ Failed: #2 Claim Mailbox\n✓ Succeeded 1/2: #1 Galactic Bazaar Bridge Auto-Fishing\n\nRegards, Obsyc',
  );
  expect(reportPreview('system', 'compact', false)).toEqual(
    reportPreview(detectSystemLanguage(), 'compact', false),
  );
});

const hook = { type: 'customWebhook' as const, url: 'https://example.org/private', headers: '', body: '{"text":"{title} {content} {time}"}' };
it.each([
  [{ url: 'file:///private' }, 'badUrl'],
  [{ url: 'https://' }, 'badUrl'],
  [{ url: 'https:example.org' }, 'badUrl'],
  [{ headers: 'broken' }, 'badHeaders'],
  [{ headers: 'X-Test: one\nx-test: two' }, 'badHeaders'],
  [{ headers: 'bad key: data' }, 'badHeaders'],
  [{ headers: 'X: a\u0000b' }, 'badHeaders'],
  [{ headers: 'X: 中文' }, 'badHeaders'],
  [{ body: '' }, 'badBody'],
  [{ body: '{"text":{content}}' }, 'badBody'],
  [{ body: '[{"{title}":1}]' }, 'badBody'],
] as const)('rejects an invalid webhook field without echoing it (%j)', (fields, issue) => {
  expect(inspectChannel({ ...hook, ...fields })).toEqual({ issue });
});

it('validates Telegram IDs and keeps the collapsed target private', () => {
  const target = { type: 'telegram' as const, botToken: '123456:synthetic-test-token-only', chatId: '-1234', messageThreadId: '' };
  expect(inspectChannel(target)).toEqual({ summary: undefined });
  expect(inspectChannel({ ...target, botToken: target.botToken + '/bad' }).issue).toBe('badTelegramToken');
  expect(inspectChannel({ ...target, chatId: '4503599627370496' }).issue).toBe('badTelegramChat');
  expect(inspectChannel({ ...target, messageThreadId: '-2' }).issue).toBe('badTelegramTopic');
  settings.telegram = true;
  try {
    const markup = renderToStaticMarkup(createElement(NotificationSection));
    expect(markup).toContain('Telegram');
    expect(markup).toContain(i18n.t('notification.channelConfigured'));
    expect(markup).not.toMatch(/synthetic|987654321|72819/);
  } finally {
    settings.telegram = false;
  }
});

it('validates Bark fields and keeps the collapsed device key private', () => {
  const target = { type: 'bark' as const, deviceKey: 'SyntheticBarkDeviceKey22', group: 'Obsyc', level: 'timeSensitive' };
  expect(inspectChannel(target)).toEqual({ summary: undefined });
  expect(inspectChannel({ ...target, deviceKey: 'https://api.day.app/SyntheticBarkDeviceKey22' }).issue).toBe('badBarkDeviceKey');
  expect(inspectChannel({ ...target, deviceKey: 'push' }).issue).toBe('badBarkDeviceKey');
  expect(inspectChannel({ ...target, group: 'line1\nline2' }).issue).toBe('badBarkGroup');
  expect(inspectChannel({ ...target, deviceKey: '', group: '🐟'.repeat(49) }).issue).toBe('badBarkGroup');
  expect(inspectChannel({ ...target, level: 'urgent' }).issue).toBe('badBarkLevel');
  expect(inspectChannel({ ...target, level: ' timeSensitive ' }).issue).toBe('badBarkLevel');
  settings.bark = true;
  try {
    const markup = renderToStaticMarkup(createElement(NotificationSection));
    expect(markup).toContain('Bark');
    expect(markup).toContain(i18n.t('notification.channelConfigured'));
    expect(markup).not.toMatch(/SyntheticBarkDeviceKey22|PrivateGroup/);
  } finally {
    settings.bark = false;
  }
});

it('validates and summarizes ServerChan Max without exposing the SendKey', () => {
  const token = 'AbCdEfGhIjKlMnOpQrStUvWx';
  const key = `scx-475415-${token}`;
  expect(token).toHaveLength(24);
  expect(inspectChannel({ type: 'serverChanMax', sendKey: key })).toEqual({ summary: undefined });
  expect(inspectChannel({ type: 'serverChanMax', sendKey: 'bad-key' })).toEqual({ issue: 'badSendKey' });
  expect(inspectChannel({ type: 'serverChanMax', sendKey: ` ${key} ` }))
    .toEqual({ summary: undefined });
  expect(inspectChannel({ type: 'serverChanMax', sendKey: '' })).toEqual({ issue: 'missing' });
  expect(inspectChannel({ type: 'serverChanMax', sendKey: `scx-12345678901234567890-${token}` }))
    .toEqual({ summary: undefined });
  for (const sendKey of [
    'bad-key',
    'sct-475415-AbCdEfGhIjKlMnOpQrStUvWx',
    'SCX-475415-AbCdEfGhIjKlMnOpQrStUvWx',
    'scx-475415-',
    'scx-abc-AbCdEfGhIjKlMnOpQrStUvWx',
    `scx-123456789012345678901-${token}`,
    `scx-475415-${token}x`,
    `scx-475415-${token.slice(0, 23)}`,
    `scx-475415-${token.slice(0, 23)}_`,
  ]) {
    expect(inspectChannel({ type: 'serverChanMax', sendKey })).toEqual({ issue: 'badSendKey' });
  }
});

it('renders ServerChan Max summaries and issues without leaking the key', () => {
  settings.serverchan = 'valid';
  try {
    const markup = renderToStaticMarkup(createElement(NotificationSection));
    expect(markup).toContain(i18n.t('notification.channelServerChanMax'));
    expect(markup).toContain(i18n.t('notification.channelConfigured'));
    expect(markup).not.toMatch(/475415|UvWx|ft07\.com/);
    expect(markup).toContain('aria-haspopup="menu"');
  } finally {
    settings.serverchan = 'invalid';
  }
  try {
    const markup = renderToStaticMarkup(createElement(NotificationSection));
    expect(markup).toContain(i18n.t('notification.badSendKey').replace(/</g, '&lt;').replace(/>/g, '&gt;'));
    expect(markup).not.toContain('AbCdEfGhIjKlMnOpQrStUvWx');
  } finally {
    settings.serverchan = '';
  }
});

it('accepts nested templates, CRLF and colons in header values', () => {
  expect(inspectChannel({ ...hook, headers: 'X-Test: a:b\r\nAccept: application/json' }))
    .toEqual({ summary: 'https://example.org' });
});

it('keeps invalid templates folded and out of manual and automatic delivery', () => {
  settings.webhook = true;
  settings.body = 'private-template';
  try {
    const html = renderToStaticMarkup(createElement(NotificationSection));
    expect(html).toContain(i18n.t('notification.badBody'));
    expect(html).not.toContain('private');
    // The independent desktop test remains available even for an invalid webhook.
    const tests = [...html.matchAll(/<button[^>]*>(.*?)<\/button>/gs)]
      .map(match => match[1].replace(/<[^>]+>/g, ''))
      .filter(label => label.includes(i18n.t('notification.sendTest')));
    expect(tests).toEqual([]);
    expect(html).not.toMatch(new RegExp(`mp-pill[^>]*>${i18n.t('notification.active').replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`));
  } finally {
    settings.webhook = false;
    settings.body = '{}';
  }
});

it.each(['system', 'zh-CN', 'zh-TW', 'en-US', 'ja-JP', 'ko-KR', 'vi-VN'])(
  'uses the host catch language for %s', language => {
    expect(catchPreviewLanguage(language)).toBe(language === 'system' ? detectSystemLanguage() : language);
  },
);

it.each(['compact', 'detailed'] as const)('keeps named jobs in %s reports without leaking QQ markup', detail => {
  for (const include of [true, false]) {
    const failure = reportPreview('zh-CN', detail, include);
    const md = failure.markdown;
    expect(md).toContain('❌');
    expect(md).toContain('：#2 领取飞件箱');
    expect(md).toContain('：#1 星空街市绕桥自动钓鱼');
    expect(failure.content).toContain('：#2 领取飞件箱');
    expect(failure.content).toContain('：#1 星空街市绕桥自动钓鱼');
    const english = reportPreview('en-US', detail, include);
    expect(english.content).toContain('#1 Galactic Bazaar Bridge Auto-Fishing');
    expect(english.markdown).toContain('#1 Galactic Bazaar Bridge Auto-Fishing');
    expect(failure.content).not.toMatch(/❌|🎣|###|\*\*/);
    expect(md.includes('进食 2 次')).toBe(include);
    expect(failure.content.includes('进食 2 次')).toBe(include);
  }
});

it('uses host-rendered QQ Markdown for each report layout', () => {
  for (const event of ['progress', 'failure'] as const) {
    const detailed = reportPreview('zh-CN', 'detailed', true, event);
    const md = detailed.markdown;
    expect(md).toMatch(/^### /);
    expect(md).not.toContain('\\#');
    expect(md).toMatch(/\n\nObsyc 敬上$/);
    const compact = reportPreview('zh-CN', 'compact', true, event);
    expect(compact.markdown).toMatch(/\n\nObsyc 敬上$/);
  }
  const rendered = renderToStaticMarkup(createElement(QqMarkdownPreview, {
    markdown: reportPreview('zh-CN', 'detailed', true, 'failure').markdown,
  }));
  expect(rendered).toContain('<blockquote');
  expect(rendered).toContain('<hr');
  expect(rendered).toContain('<strong');
  expect(rendered).not.toContain('###');
  expect(rendered).not.toContain('**');
});

it.each([
  ['unknown', 'weixin_candidate', 'unknown', 'confirmOnPhone'],
  ['failed', 'weixin_too_long', 'not_started', 'weixinTooLong'],
  ['failed', 'weixin_rejected', 'rejected', 'segmentRejected'],
  ['partial', 'qq_rejected', 'rejected', 'segmentRejected'],
  ['unknown', 'response_read_failed', 'unknown', 'segmentUnknown'],
] as const)('shares %s / %s evidence across cards and host history', (status, safeErrorCode, state, hint) => {
  const multi = safeErrorCode === 'qq_rejected' || safeErrorCode === 'response_read_failed';
  const index = multi ? 2 : 1;
  const channel = {
    type: multi ? 'qqBot' as const : 'clawbotLive' as const, id: 'masked',
    status, phase: state === 'not_started' ? 'validation' as const : 'response' as const,
    currentSegment: { index, state }, acceptedSegments: index - 1, totalSegments: index,
    safeErrorCode, error: 'https://private.invalid/secret',
  };
  const card = renderToStaticMarkup(createElement(DeliveryReceipt, { result: channel }));
  const history = renderToStaticMarkup(createElement(NotificationHistory, { snapshot: {
    automatic: [{ requestId: 'fixture', source: 'completed', startedAt: 1, runId: null, finishedAt: 2, channels: [channel] }],
    tests: [],
  } }));
  for (const html of [card, history]) {
    expect(html).toContain(i18n.t('notification.' + hint, { index }));
    expect(html).toContain(i18n.t('notification.deliveryStatus.' + status));
    expect(html).not.toContain('private.invalid');
  }
});

it('renders the current history, including empty, pending and omitted states', () => {
  const empty = renderToStaticMarkup(createElement(NotificationHistory, { snapshot: { automatic: [], tests: [] } }));
  expect(empty).toContain(i18n.t('notification.historyEmpty'));
  const entry = { requestId: 'auto', source: 'completed' as const, runId: null, startedAt: 1,
    finishedAt: null, channels: [
      { type: 'customWebhook' as const, id: 'abcdefgh' },
      { type: 'qqBot' as const, id: 'qqsample' },
      { type: 'serverChanMax' as const, id: 'scmsamp1' },
      { type: 'clawbotLive' as const, id: 'wxsample' },
      { type: 'other' as const, id: 'fallback' },
    ], omittedChannels: 3 };
  const html = renderToStaticMarkup(createElement(NotificationHistory, { snapshot: {
    automatic: [entry], tests: [{ ...entry, requestId: 'test', source: 'test' }],
  } }));
  expect(html).toContain(i18n.t('notification.historyAutomatic'));
  expect(html).toContain(i18n.t('notification.lastSendTest'));
  expect(html).toContain(i18n.t('notification.historyPending'));
  expect(html).toContain(i18n.t('notification.historyOmittedChannels', { count: 3 }));
  expect(html).toContain(`${i18n.t('notification.channelCustomWebhook')} abcdefgh`);
  expect(html).toContain(`${i18n.t('notification.channelQqBot')} qqsample`);
  expect(html).toContain(`${i18n.t('notification.channelServerChanMax')} scmsamp1`);
  expect(html).toContain(`${i18n.t('notification.channelWeixin')} wxsample`);
  expect(html).toContain(`${i18n.t('notification.historyOtherChannel')} fallback`);
});

it('keeps six-pond progress off for legacy queues and route tests', () => {
  const spec = taskProgressSpec('six_fishing')!;
  expect(taskInterval({}, spec)).toBe('off');
  const toggle = { type: 'switch', value: true };
  expect(taskInterval({ SixFishing_IntervalNotify: toggle, SixFishing_RouteOnly: toggle }, spec)).toBe('off');
  expect(taskProgressSpec('six_calibration')).toBeUndefined();
});

it('uses the Bazaar task default and rejects invalid progress intervals', () => {
  const spec = taskProgressSpec('fishing_bazaar_bridge')!;
  const toggle = { type: 'switch', value: true };
  expect(taskInterval({}, spec)).toBe('off');
  expect(taskInterval({ BazaarFishing_IntervalNotify: toggle }, spec)).toBe(30);
  for (const [minutes, expected] of [['1', 1], ['9999', 9999], ['0', 'invalid'], ['10000', 'invalid'], ['', 'invalid'], ['1.5', 'invalid'], [' 30', 'invalid']] as const) {
    expect(taskInterval({
      BazaarFishing_IntervalNotify: toggle,
      BazaarFishing_IntervalMinutes: { type: 'input', values: { minutes } },
    }, spec)).toBe(expected);
  }
});

it.each([true, false])('links to remote access without duplicating Bot switches (desktop=%s)', (desktop) => {
  settings.desktop = desktop;
  const html = renderToStaticMarkup(createElement(NotificationSection));
  expect(html).not.toContain(`aria-label="${i18n.t('notification.botCommands')}"`);
  expect(html).not.toContain(`aria-label="${i18n.t('notification.botControl')}"`);
  expect(html).toContain(i18n.t('notification.botRemoteRedirectAction'));
  settings.desktop = true;
});

it('matches tree interval input validation without changing legacy fishing options', () => {
  const spec = taskProgressSpec('tree_chopping')!;
  const toggle = { TreeChopping_IntervalNotify: { type: 'switch', value: true } };
  expect(taskInterval(toggle, spec)).toBe(30);
  for (const minutes of ['+1', '0001', '', '0', '10000']) {
    expect(taskInterval({ ...toggle, TreeChopping_IntervalMinutes: { type: 'input', values: { minutes } } }, spec)).toBe('invalid');
  }
});

it('disables duplicate destinations and permits individual removal', () => {
  settings.duplicate = settings.webhook = true;
  try {
    const markup = renderToStaticMarkup(createElement(NotificationSection));
    const cards = markup.match(/<article.*?<\/article>/gs)!;
    expect(cards).toHaveLength(2);
    for (const card of cards) {
      expect(card).toContain(i18n.t('notification.duplicateId'));
      expect(card).toContain(i18n.t('common.delete'));
      expect(card).not.toContain(i18n.t('notification.sendTest'));
      expect(card).not.toContain('<input');
    }
  } finally {
    settings.duplicate = settings.webhook = false;
  }
});

it('renders resolved preview data independently of UI settings', async () => {
  const { reportPreview } = await import('@/notifications/reportPreview');
  const example = reportPreview('en-US', 'detailed', true, 'progress');
  expect(example.title).toContain('12-16');
  expect(example.content).toContain('Rainbow Trout');
  expect(example.markdown).toContain('Rainbow Trout');
});

it.each([
  { desktop: true, secret: '' },
  { desktop: true, secret: '   ' },
  { desktop: false, secret: '' },
])('does not claim a QQ binding with a missing, blank or hidden secret ($desktop)', ({ desktop, secret }) => {
  settings.desktop = desktop;
  settings.markdown = true;
  settings.qqSecret = secret;
  try {
    const html = renderToStaticMarkup(createElement(NotificationSection));
    expect(html).toContain(i18n.t('notification.qqBindButton'));
    expect(html).not.toContain(i18n.t('notification.qqRebind'));
    expect(html).not.toContain('AppID 123');
  } finally {
    settings.desktop = true;
    settings.markdown = false;
    settings.qqSecret = '';
  }
});

it('shows the actual format controls in filtered results without unlocking a channel', () => {
  const render = () => renderToStaticMarkup(createElement(SettingFilter.Provider, {
    value: (...keys: string[]) => keys.includes('notification.qqFormat'),
  }, createElement(NotificationSection))).match(/<article.*?<\/article>/s)?.[0];
  settings.markdown = true;
  settings.qqSecret = 'test-only';
  try {
    expect(render()).not.toContain(i18n.t('notification.qqMarkdownHint'));
    expect(render()).toMatch(/aria-pressed="true"[^>]*>Markdown</);
    settings.locked = true;
    const locked = render();
    expect(locked).toContain(i18n.t('notification.lockedChannelSummary'));
    expect(locked).not.toMatch(/aria-pressed|AppID 123|test-only/);
  } finally {
    settings.markdown = settings.locked = false;
    settings.qqSecret = '';
  }
});

it('indexes notification aliases only on supported platforms', () => {
  const terms = (desktop: boolean, windows: boolean) => availableChannels(key => key, desktop, windows)
    .flatMap(({ label, aliases }) => [label, ...aliases]);
  expect(terms(true, true)).toContain('操作系统通知');
  expect(terms(true, false)).not.toContain('操作系统通知');
  expect(terms(true, false)).toContain('ClawBot');
  expect(terms(false, true)).not.toContain('ClawBot');
  expect(terms(false, true)).toContain('notification.channelServerChanMax');
});
