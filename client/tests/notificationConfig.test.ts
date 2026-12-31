import preferences from './notificationPreferences.json';
import { describe, expect, it } from 'vitest';
import { defaultExternalNotificationSettings, type AppSettings, type ExternalNotificationSettings } from '@/types/config';
import { sanitizeCredentialBackup } from '@/stores/configFile';
import { duplicateChannelIds } from '@/notifications/channel';
import {
  loadExternalNotificationSettings,
  serializeExternalNotificationSettings,
} from '@/utils/notificationConfig';

function encodeLegacySecret(plaintext: string, keyMaterial: string): string {
  const key = new TextEncoder().encode(keyMaterial);
  const bytes = new TextEncoder().encode(plaintext);
  const xored = bytes.map((byte, index) => byte ^ key[index % key.length]);
  return btoa(String.fromCharCode(...xored));
}

describe('external notification config migration and normalization', () => {
  it('drops the old GET setting even when the channel list is malformed', () => {
    for (const externalNotification of [undefined, { configs: 'invalid' }]) {
      const settings = { runResultWebhook: 'https://legacy.example', externalNotification };
      expect(loadExternalNotificationSettings(settings as unknown as AppSettings))
        .toEqual(defaultExternalNotificationSettings);
    }
  });

  it('removes retired channels before decryption, backup and reload', () => {
    const settings = {
      runResultWebhook: 'enc:v2:retired',
      externalNotification: {
        delivery: { enable: true, detailLevel: 'compact' },
        configs: [{ type: 'legacyWebhook', id: 'old', url: 'enc:v2:retired' }],
      },
    };
    const runtime = loadExternalNotificationSettings(settings as unknown as AppSettings);
    expect(runtime.delivery.enable).toBe(false);
    expect(serializeExternalNotificationSettings(runtime).configs).toEqual([]);
    const backup = sanitizeCredentialBackup(JSON.stringify({ settings }))!;
    expect(backup).not.toMatch(/retired|legacyWebhook|runResultWebhook/);
    expect(loadExternalNotificationSettings(JSON.parse(backup).settings)).toEqual(runtime);
  });

  it('reads legacy v1 and prepares plaintext for authenticated encryption', () => {
    const encoded = 'enc:v1:' + encodeLegacySecret('old-key', 'MXU-NOTIFICATION-project');
    const migrated = loadExternalNotificationSettings({
      externalNotification: {
        ...defaultExternalNotificationSettings,
        configs: [{ type: 'customWebhook', id: 'old', url: encoded, headers: '', body: '{}' }],
      },
    }, 'project');
    expect(serializeExternalNotificationSettings(migrated).configs[0]).toMatchObject({ url: 'old-key' });
  });

  it('prefers botCommands over legacy qqCommands, separates botControl, and defaults both to disabled', () => {
    const load = (delivery: Record<string, unknown>) => loadExternalNotificationSettings({
      externalNotification: { delivery: { enable: true, ...delivery }, configs: [] },
    } as unknown as AppSettings).delivery;
    expect(load({}).botCommands).toBe(false);
    expect(load({}).botControl).toBe(false);
    expect(load({ qqCommands: true }).botCommands).toBe(true);
    expect(load({ qqCommands: false }).botCommands).toBe(false);
    expect(load({ botCommands: true, qqCommands: false }).botCommands).toBe(true);
    expect(load({ botCommands: false, qqCommands: true }).botCommands).toBe(false);
    expect(load({ botCommands: true }).botControl).toBe(false);
    expect(load({ botCommands: true, botControl: true }).botControl).toBe(true);

    const saved = serializeExternalNotificationSettings({
      delivery: {
        ...defaultExternalNotificationSettings.delivery,
        botCommands: false,
        botControl: true,
        qqCommands: true,
      },
      configs: [],
    }).delivery;
    expect(saved.botCommands).toBe(false);
    expect(saved.botControl).toBe(true);
    expect('qqCommands' in saved).toBe(false);
  });

  it('keeps the automatic switch editable when the host masks all saved channels', () => {
    const settings = loadExternalNotificationSettings({
      externalNotification: { configs: [null], delivery: { enable: true, botCommands: true } },
    } as unknown as AppSettings);
    expect(settings.configs).toEqual([]);
    expect(settings.delivery.enable).toBe(true);
    settings.delivery.enable = false;
    settings.delivery.botCommands = false;
    expect(serializeExternalNotificationSettings(settings).delivery)
      .toMatchObject({ enable: false, botCommands: false });
  });

  it('defaults to disabled with empty configs when no settings exist', () => {
    const s = loadExternalNotificationSettings({});
    expect(s.configs).toHaveLength(0);
    expect(s.delivery.enable).toBe(false);
    expect(s.delivery.sendOnRadiantCatch).toBe(true);
  });

  it('defaults missing radiant catch delivery to enabled and preserves an explicit opt-out', () => {
    const missing = loadExternalNotificationSettings({
      externalNotification: {
        delivery: { enable: true },
        configs: [],
      } as unknown as ExternalNotificationSettings,
    });
    expect(missing.delivery.sendOnRadiantCatch).toBe(true);

    const optedOut = loadExternalNotificationSettings({
      externalNotification: {
        delivery: { enable: true, sendOnRadiantCatch: false },
        configs: [],
      } as unknown as ExternalNotificationSettings,
    });
    expect(optedOut.delivery.sendOnRadiantCatch).toBe(false);
  });

  it.each([false, true])('persists the whale effect choice %s independently of delivery', radiantWhale => {
    const settings = loadExternalNotificationSettings({ externalNotification: {
      delivery: { enable: false, radiantWhale }, configs: [],
    } } as unknown as AppSettings);
    const saved = serializeExternalNotificationSettings(settings, []);
    expect(saved.delivery.radiantWhale).toBe(radiantWhale);
    expect(saved.delivery.enable).toBe(false);
  });

  it.each([undefined, true, false])('round trips radiant preference %s without changing a locked channel', initial => {
    const locked = [{
      field: 'headers', reason: 'keyMissing',
      scope: { kind: 'externalNotification', channelId: 'stable', index: 0 },
    }] as const;
    const configs = [{
      id: 'stable', type: 'customWebhook' as const, url: 'https://example.invalid',
      headers: 'enc:v2:fixture', body: '{}', enabled: false,
    }];
    const delivery = { ...defaultExternalNotificationSettings.delivery };
    if (initial === undefined) delete delivery.sendOnRadiantCatch;
    else delivery.sendOnRadiantCatch = initial;
    const loaded = loadExternalNotificationSettings({ externalNotification: { delivery, configs } }, undefined, locked);
    expect(loaded.delivery.sendOnRadiantCatch).toBe(initial !== false);
    for (const value of [initial !== false, initial === false]) {
      loaded.delivery.sendOnRadiantCatch = value;
      const saved = serializeExternalNotificationSettings(loaded, locked);
      const restored = loadExternalNotificationSettings({ externalNotification: saved }, undefined, locked);
      expect(restored.configs).toEqual(configs);
      expect(restored.delivery).toEqual({ ...delivery, sendOnRadiantCatch: value });
    }
  });

  it('preserves the order and delivery preferences of remaining channels', () => {
    const mixed = {
      externalNotification: {
        delivery: { enable: true, detailLevel: 'compact', includeFishingStats: false },
        configs: [
          { id: 'q', type: 'qqBot', appId: 'kept' },
          { id: 'old', type: 'legacyWebhook', url: 'https://legacy.example/' },
          { id: 'unknown', type: 'serverChan' },
          { id: 'custom', type: 'customWebhook', url: 'https://a.example/' },
        ],
      },
    };
    const saved = serializeExternalNotificationSettings(
      loadExternalNotificationSettings(mixed as unknown as AppSettings),
    );
    expect(saved.configs.map((c) => c.id)).toEqual(['q', 'custom']);
    expect(saved.delivery).toMatchObject(mixed.externalNotification.delivery);
    expect(loadExternalNotificationSettings({ externalNotification: saved })).toEqual(saved);
  });

  it('keeps the in-memory snapshot stable before the desktop encryption boundary', () => {
    const runtime = loadExternalNotificationSettings({
      externalNotification: {
        delivery: { enable: true, sendWhenComplete: true, sendWhenError: true },
        configs: [
          {
            id: 'c1',
            type: 'customWebhook',
            url: 'https://a.example/token',
            headers: 'Authorization: Bearer abc',
            body: '{"k":"{title}"}',
          },
        ],
      },
    });
    const saved = serializeExternalNotificationSettings(runtime);
    const savedCfg = saved.configs[0];
    expect(savedCfg.type).toBe('customWebhook');
    if (savedCfg.type === 'customWebhook') {
      expect(savedCfg).toEqual(runtime.configs[0]);
    }

    const back = loadExternalNotificationSettings({ externalNotification: saved });
    const backCfg = back.configs[0];
    expect(backCfg.type).toBe('customWebhook');
    if (backCfg.type === 'customWebhook') {
      expect(backCfg.url).toBe('https://a.example/token');
      expect(backCfg.headers).toBe('Authorization: Bearer abc');
      expect(backCfg.body).toBe('{"k":"{title}"}');
    }
  });

  it('reads unprefixed plaintext fields and preserves undecryptable values without clearing', () => {
    const plain = loadExternalNotificationSettings({
      externalNotification: {
        delivery: { enable: false, sendWhenComplete: true, sendWhenError: true },
        configs: [
          {
            id: 'c1',
            type: 'customWebhook',
            url: 'https://a.example/',
            headers: '',
            body: 'plain-body',
          },
        ],
      },
    });
    expect(plain.configs[0].type === 'customWebhook' && plain.configs[0].body).toBe('plain-body');

    const corrupted = loadExternalNotificationSettings({
      externalNotification: {
        delivery: { enable: false, sendWhenComplete: true, sendWhenError: true },
        configs: [
          {
            id: 'c1',
            type: 'customWebhook',
            url: 'enc:v1:%%%invalid%%%',
            headers: '',
            body: '',
          },
        ],
      },
    });
    expect(corrupted.configs[0].type === 'customWebhook' && corrupted.configs[0].url).toBe(
      '%%%invalid%%%',
    );
  });

  it('preserves QQ fields before the desktop encryption boundary', () => {
    const runtime = loadExternalNotificationSettings({
      externalNotification: {
        delivery: { enable: true, sendWhenComplete: true, sendWhenError: true },
        configs: [
          {
            id: 'q1',
            type: 'qqBot',
            appId: '1024',
            appSecret: 'plain-secret',
            userOpenid: 'OPENID_X',
          },
        ],
      },
    });
    expect(runtime.configs).toHaveLength(1);
    expect(runtime.configs[0]).toMatchObject({ type: 'qqBot', format: 'plain' });
    if (runtime.configs[0].type === 'qqBot') runtime.configs[0].format = 'markdown';

    const saved = serializeExternalNotificationSettings(runtime);
    const savedQq = saved.configs[0];
    expect(savedQq.type).toBe('qqBot');
    if (savedQq.type === 'qqBot') {
      expect(savedQq.format).toBe('markdown');
      expect(savedQq.appSecret).toBe('plain-secret');
      expect(savedQq.appId).toBe('1024');
      expect(savedQq.userOpenid).toBe('OPENID_X');
    }

    const back = loadExternalNotificationSettings({ externalNotification: saved });
    expect(back.configs[0]).toMatchObject({ format: 'markdown' });
    expect(back.configs[0].type === 'qqBot' && back.configs[0].appSecret).toBe('plain-secret');
  });

  it('only persists Telegram connection fields and requires explicit automatic opt-in', () => {
    const target = { type: 'telegram', id: 'tg', botToken: 'sentinel', chatId: '-98765', messageThreadId: '42' };
    const runtime = loadExternalNotificationSettings({
      externalNotification: {
        delivery: { enable: false },
        configs: [{ ...target, url: 'https://invalid.test' }, { ...target, id: 'bad', enabled: true, messageThreadId: 7 }],
      } as unknown as ExternalNotificationSettings,
    });
    expect(runtime.configs[0]).toEqual({ ...target, enabled: false });
    expect(runtime.configs[1]).toMatchObject({ enabled: false, chatId: '' });
    expect(loadExternalNotificationSettings({ externalNotification: serializeExternalNotificationSettings(runtime) })).toEqual(runtime);
  });

  it('normalizes Bark fields, defaults invalid levels to active and requires explicit opt-in', () => {
    const runtime = loadExternalNotificationSettings({
      externalNotification: {
        delivery: { enable: false },
        configs: [
          { type: 'bark', id: 'bk', deviceKey: 'SyntheticBarkDeviceKey22', group: 'Obsyc', level: 'timeSensitive', url: 'https://invalid.test' },
          { type: 'bark', id: 'bad', enabled: true, deviceKey: 'SyntheticBarkDeviceKey22', group: 99, level: 'urgent' },
        ],
      } as unknown as ExternalNotificationSettings,
    });
    expect(runtime.configs[0]).toEqual({
      id: 'bk', type: 'bark', enabled: false,
      deviceKey: 'SyntheticBarkDeviceKey22', group: 'Obsyc', level: 'timeSensitive',
    });
    expect(runtime.configs[1]).toEqual({
      id: 'bad', type: 'bark', enabled: true,
      deviceKey: 'SyntheticBarkDeviceKey22', group: '', level: 'active',
    });
    expect(loadExternalNotificationSettings({ externalNotification: serializeExternalNotificationSettings(runtime) })).toEqual(runtime);
  });

  it('round-trips ServerChan Max sendKey and decrypts legacy v1 values', () => {
    const key = 'scx-475415-AbCdEfGhIjKlMnOpQrStUvWx';
    const project = 'project';
    const encoded = 'enc:v1:' + encodeLegacySecret(key, `MXU-NOTIFICATION-${project}`);
    const runtime = loadExternalNotificationSettings({
      externalNotification: {
        delivery: { enable: true, sendWhenComplete: true, sendWhenError: true },
        configs: [
          { id: 'scm', type: 'serverChanMax', sendKey: encoded },
          { id: 'bad', type: 'serverChanMax', sendKey: 123 },
        ],
      } as unknown as ExternalNotificationSettings,
    }, project);
    expect(runtime.configs).toHaveLength(2);
    expect(runtime.configs[0]).toMatchObject({ type: 'serverChanMax', sendKey: key });
    expect(runtime.configs[1]).toMatchObject({ type: 'serverChanMax', sendKey: '' });

    const saved = serializeExternalNotificationSettings(runtime);
    expect(saved.configs[0]).toMatchObject({ type: 'serverChanMax', sendKey: key });
    expect(loadExternalNotificationSettings({ externalNotification: saved })).toEqual(runtime);
  });

  it('fills missing defaults and isolates fields with invalid runtime types', () => {
    const missing = loadExternalNotificationSettings({
      externalNotification: {
        delivery: { enable: true },
        configs: [{ id: 'c1', type: 'customWebhook' }],
      } as unknown as ExternalNotificationSettings,
    });
    expect(missing.delivery.sendWhenComplete).toBe(true);
    expect(missing.delivery.sendWhenError).toBe(true);
    if (missing.configs[0].type === 'customWebhook') {
      expect(missing.configs[0].url).toBe('');
      expect(missing.configs[0].body).toBe('');
    }

    const wrongTypes = loadExternalNotificationSettings({
      externalNotification: {
        configs: [
          { id: 123, type: 'customWebhook', url: 456, headers: true, body: null, format: 123 },
          { id: 'q1', type: 'qqBot', format: 42, qqMarkdown: false, appId: 999, appSecret: 's', userOpenid: 'o' },
        ],
      } as unknown as ExternalNotificationSettings,
    } as AppSettings);
    expect(wrongTypes.configs[0]).not.toHaveProperty('format');
    expect(wrongTypes.configs[1]).toMatchObject({ format: 'plain' });
    expect(wrongTypes.configs[1]).not.toHaveProperty('qqMarkdown');
    expect(typeof wrongTypes.configs[0].id).toBe('string');
    expect(wrongTypes.configs[0].id).not.toBe('123');
    if (wrongTypes.configs[0].type === 'customWebhook') {
      expect(wrongTypes.configs[0].url).toBe('');
      expect(wrongTypes.configs[0].headers).toBe('');
      expect(wrongTypes.configs[0].body).toBe('');
    }
    if (wrongTypes.configs[1].type === 'qqBot') {
      expect(wrongTypes.configs[1].appId).toBe('');
      expect(wrongTypes.configs[1].appSecret).toBe('s');
    }
  });
});

it('keeps manual stop notifications off by default and persists opt-in', () => {
  const settings = loadExternalNotificationSettings({});
  expect(settings.delivery.sendWhenStopped).toBe(false);
  settings.delivery.sendWhenStopped = true;
  const externalNotification = serializeExternalNotificationSettings(settings);
  expect(loadExternalNotificationSettings({ externalNotification }).delivery.sendWhenStopped).toBe(true);
});

it('round-trips an explicit channel opt-out while leaving absent and malformed flags unset', () => {
  const old = { id: 'old', type: 'customWebhook', url: 'https://example.org', headers: '', body: '' } as const;
  const qq = { id: 'qq', type: 'qqBot', appId: '', appSecret: '', userOpenid: '', enabled: false } as const;
  const malformed = { ...old, id: 'malformed', enabled: 'false' };
  const runtime = loadExternalNotificationSettings({
    externalNotification: {
      ...defaultExternalNotificationSettings,
      configs: [old, qq, malformed],
    } as unknown as ExternalNotificationSettings,
  });
  const saved = serializeExternalNotificationSettings(runtime);
  expect(saved.configs.map((config) => config.enabled)).toEqual([undefined, false, undefined]);
  expect(loadExternalNotificationSettings({ externalNotification: saved })).toEqual(runtime);
});

it('preserves the original IDs and flags explicit duplicates across types', () => {
  const hook = { type: 'customWebhook', url: 'https://example.org', body: '{}', headers: '' };
  const reserved = '__legacy_channel_idx_0__';
  const configs = [hook, { ...hook, id: reserved }, { ...hook, id: '__explicit__:' + reserved },
    { ...hook, id: 'dup' }, { type: 'qqBot', id: 'dup', appId: '1', appSecret: '2', userOpenid: '3' }];
  const loaded = loadExternalNotificationSettings({
    externalNotification: { configs, delivery: { enable: true } },
  } as AppSettings);
  expect(loaded.configs.map(c => c.id)).toEqual([
    reserved, '__explicit__:' + reserved, '__explicit__:__explicit__:' + reserved, 'dup', 'dup',
  ]);
  expect(duplicateChannelIds(loaded.configs)).toEqual(new Set(['dup']));
  const saved = serializeExternalNotificationSettings(loaded);
  expect(saved.configs.map(c => c.id)).toEqual(['', reserved, '__explicit__:' + reserved, 'dup', 'dup']);
  expect(saved.configs[0]).toMatchObject({ legacyChannelIndex: 0 });
});

it.each(preferences)('shares host preference defaults for $input', ({ input, expected }) => {
  const settings = { externalNotification: { configs: [], delivery: input } } as unknown as AppSettings;
  const { delivery } = loadExternalNotificationSettings(settings);
  expect(delivery).toMatchObject(expected);
  expect(delivery).not.toHaveProperty('futureFlag');
});

it('flags oversized channel lists without silently truncating imported entries', () => {
  const configs = Array.from({ length: 65 }, (_, i) => ({
    id: `ch-${i}`,
    type: 'customWebhook' as const,
    url: `https://example.org/${i}`,
    headers: '',
    body: '{}',
  }));
  const loaded = loadExternalNotificationSettings({
    externalNotification: { delivery: defaultExternalNotificationSettings.delivery, configs },
  });
  expect(loaded.configs).toHaveLength(65);
});
