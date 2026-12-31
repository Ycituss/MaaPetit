import { describe, expect, it } from 'vitest';
import boundaryCases from './exportPrivacyBoundary.json';

import type { ExternalNotificationSettings } from '../src/types/config';
import type { ProjectInterface } from '../src/types/interface';
import {
  buildClientConfigSnapshot,
  formatDiagnosticSnapshotLines,
  toExportClientContext,
  toWebLogExport,
  type ClientConfigSnapshotInput,
} from '../src/utils/diagnosticContext';
import type { FileLoggerStatus } from '../src/utils/fileLogWriter';

const projectInterface: ProjectInterface = {
  interface_version: 2,
  name: 'Obsyc',
  version: '0.2.2',
  controller: [
    { name: 'win', type: 'Win32' },
    { name: 'adb', type: 'Adb' },
  ],
  resource: [{ name: 'Official', path: ['resource'] }],
  task: [],
};

const externalNotification: ExternalNotificationSettings = {
  delivery: {
    enable: true,
    sendWhenComplete: true,
    sendWhenError: true,
  },
  configs: [
    {
      id: 'webhook',
      type: 'customWebhook',
      url: 'https://hooks.example/secret-token',
      headers: 'Authorization: Bearer secret-header',
      body: '{"token":"secret-body"}',
    },
    {
      id: 'qq',
      type: 'qqBot',
      appId: 'appId-value',
      appSecret: 'qq-secret',
      userOpenid: 'openid-abc',
    },
  ],
};

const logFileStatus: FileLoggerStatus = {
  state: 'ready',
  logsDir: '/secret/location/debug',
  logFileName: '2026-12-10-1.log',
  queuedCount: 0,
  droppedCount: 1,
  writtenLines: 12,
  writtenBatches: 2,
  retryCount: 3,
  lastDiagnostic: {
    phase: 'append',
    kind: 'transient',
    message: 'ENOENT /secret/location/debug',
    attempt: 1,
    error: new Error('secret error'),
  },
};

const input: ClientConfigSnapshotInput = {
  projectInterface,
  projectName: 'Obsyc',
  projectVersion: '0.2.2',
  clientVersion: '0.2.2',
  mode: 'prod',
  obsycfwVersion: '5.0.0',
  os: 'windows',
  osVersion: 'Windows 11',
  arch: 'x86_64',
  tauriVersion: '2.7.1',
  elevated: true,
  webview2Mode: 'bundled',
  locale: 'zh-CN',
  uiLanguage: 'zh-CN',
  timezone: 'Asia/Shanghai',
  autostartEnabled: true,
  launchedByAutostart: false,
  quitAfterRun: true,
  autoRunOnLaunch: false,
  autoStartConfigured: true,
  activeInstance: { controllerName: 'adb', resourceName: 'Official' },
  instances: [{ controllerName: 'win' }, { controllerName: 'adb' }, { controllerName: 'missing' }],
  updateChannel: 'beta',
  autoUpdate: true,
  proxyUrl: 'http://alice:pa55@127.0.0.1:7890',
  tcpCompatMode: true,
  hdrCaptureMode: 'force',
  hdrBrightness: 120,
  minimizeToTray: true,
  webServerEnabled: true,
  allowLanAccess: false,
  logRetentionDays: 14,
  devMode: true,
  externalNotification,
  logFileStatus,
};

function entries(inputValue: ClientConfigSnapshotInput): Record<string, string> {
  return Object.fromEntries(
    buildClientConfigSnapshot(inputValue).entries.map(({ key, value }) => [key, value]),
  );
}

function joinedLines(inputValue: ClientConfigSnapshotInput): string {
  return formatDiagnosticSnapshotLines(buildClientConfigSnapshot(inputValue)).join('\n');
}

describe('whitelisted client snapshot', () => {
  it('extracts controller types, counts and switches', () => {
    const snapshot = entries(input);

    expect(snapshot.activeControllerType).toBe('Adb');
    expect(snapshot.activeResourceName).toBe('Official');
    expect(snapshot.instanceCount).toBe('3');
    expect(snapshot.controllerCounts).toBe('Adb×1, Win32×1, unknown×1');
    expect(snapshot.webview2Mode).toBe('bundled');
    expect(snapshot.uiLanguage).toBe('zh-CN');
    expect(entries({ webview2Mode: 'n/a' }).webview2Mode).toBe('n/a');
    expect(snapshot.proxyScheme).toBe('http');
    expect(snapshot.externalNotification).toBe(
      'enabled=true (customWebhook×1, qqBot×1)',
    );
    expect(snapshot.autostartEnabled).toBe('true');
    expect(snapshot.launchedByAutostart).toBe('false');
    expect(snapshot.quitAfterRun).toBe('true');
    expect(snapshot.autoStartConfigured).toBe('true');
    expect(snapshot.updateChannel).toBe('beta');
    expect(snapshot.currentLogFile).toBe('2026-12-10-1.log');
    expect(snapshot.fileLoggerStatus).toBe(
      'state=ready writtenLines=12 writtenBatches=2 droppedCount=1 retryCount=3 lastDiagnostic=append:transient#1',
    );
  });

  it('never emits credentials, paths, addresses, window titles or custom names', () => {
    const raw = {
      ...input,
      cdk: 'cdk-value',
      cdkEncrypted: 'enc-cdk',
      githubPat: 'ghp_abcdefghijklmnopqrstuvwxyz',
      githubPatEncrypted: 'enc-pat',
      password: 'hunter2',
      connectedProgramPath: 'C:\\Users\\alice\\Game\\game.exe',
      backgroundImage: 'C:\\Users\\alice\\Pictures\\bg.png',
      webview2Path: 'C:\\Users\\alice\\WebView2',
      adbAddress: '127.0.0.1:5555',
      adbSerial: 'ADB-123456',
      windowTitle: 'Private Window Title',
      instanceName: 'Private Instance',
      schedulePolicyName: 'Private Schedule',
      activeInstance: {
        controllerName: 'adb',
        resourceName: 'Official',
        name: 'Private Instance',
        windowTitle: 'Private Window Title',
      },
      instances: [
        { controllerName: 'win', name: 'Private Instance' },
        { controllerName: 'adb', schedulePolicyName: 'Private Schedule' },
      ],
    } as unknown as ClientConfigSnapshotInput;

    const text = joinedLines(raw);
    for (const secret of [
      'cdk-value',
      'enc-cdk',
      'ghp_abcdefghijklmnopqrstuvwxyz',
      'enc-pat',
      'hunter2',
      'alice',
      '127.0.0.1',
      '5555',
      'ADB-123456',
      'Private Window Title',
      'Private Instance',
      'Private Schedule',
      'secret-token',
      'secret-header',
      'secret-body',
      'qq-secret',
      'openid-abc',
      'appId-value',
      '/secret/location',
    ]) {
      expect(text).not.toContain(secret);
    }
  });

  it('omits absent optional fields instead of emitting placeholders', () => {
    const snapshot = entries({});
    expect(snapshot).toEqual({});
    expect(formatDiagnosticSnapshotLines(buildClientConfigSnapshot({}))).toEqual([]);
  });

  it('maps proxy schemes without exposing host, port or credentials', () => {
    expect(entries({ proxyUrl: 'socks5://user:pass@10.0.0.2:1080' }).proxyScheme).toBe(
      'socks5',
    );
    expect(entries({ proxyUrl: 'https://user:pass@example.com:443' }).proxyScheme).toBe(
      'https',
    );
    expect(entries({ proxyUrl: 'ftp://example.com' }).proxyScheme).toBe('other');
    expect(entries({ proxyUrl: '' }).proxyScheme).toBe('none');
    expect(entries({}).proxyScheme).toBeUndefined();
  });

  it('summarizes disabled and empty notification setups', () => {
    const disabled: ExternalNotificationSettings = {
      delivery: { enable: false, sendWhenComplete: true, sendWhenError: true },
      configs: [{ id: 'webhook', type: 'customWebhook', headers: '', body: '{}', url: 'https://example.com/x' }],
    };
    expect(entries({ externalNotification: disabled }).externalNotification).toBe('disabled');
    expect(
      entries({
        externalNotification: {
          delivery: { enable: true, sendWhenComplete: true, sendWhenError: true },
          configs: [],
        },
      }).externalNotification,
    ).toBe('enabled=true');
  });

  it('builds a Rust export payload without raw diagnostic messages', () => {
    const payload = toExportClientContext(buildClientConfigSnapshot(input));

    expect(payload.clientVersion).toBe('0.2.2');
    expect(payload.obsycfwVersion).toBe('5.0.0');
    expect(payload.currentLogFile).toBe('2026-12-10-1.log');
    expect(payload.locale).toBe('zh-CN');
    expect(payload.timezone).toBe('Asia/Shanghai');
    expect(payload.fileLoggerStatus).toContain('state=ready');
    expect(payload.summaryLines).toContain('uiLanguage: zh-CN');
    expect(payload.summaryLines.length).toBeGreaterThan(5);
    expect(payload.summaryLines).toContain('activeControllerType: Adb');
    // 已由 [Environment] / [Client context] 单独展示的字段不再重复进 Snapshot。
    for (const key of [
      'os:',
      'clientVersion:',
      'obsycfwVersion:',
      'fileLoggerStatus:',
      'currentLogFile:',
    ]) {
      expect(payload.summaryLines.some((line) => line.startsWith(key))).toBe(false);
    }
    expect(JSON.stringify(payload)).not.toContain('/secret/location');
  });
});

it('exports only safe log fields and anonymous groups', () => {
  const logs = ['UID: 123456', 'CN:999999999', 'token=private', 'error 404'].map(message => ({
    timestamp: new Date(0), id: 'private', type: 'info' as const, html: 'private', message,
  }));
  const output = JSON.stringify(toWebLogExport({ private: logs }));
  expect(output).not.toMatch(/private|123456|999999999/);
  expect(output).toContain('error 404');
});

it('removes local paths while keeping event prefixes and relative paths', () => {
  const messages = [
    'D:\\私人目录\\project name', 'E:\\\\private dir\\\\config', 'd:/private\\resource',
    '\\\\server\\share', 'file:///Users/private', '/var/tmp/data', '//host/share',
  ].map(path => 'error 404 ' + path);
  messages.push('version 0.2.6-beta.9', 'resource/data/test.json');
  const logs = messages.map(message => ({
    timestamp: new Date(0), id: 'test', type: 'info' as const, message,
  }));
  expect(toWebLogExport({ logs })['instance-1'].map(entry => entry.message)).toEqual([
    ...Array(7).fill('error 404 [PATH]'), 'version 0.2.6-beta.9', 'resource/data/test.json',
  ]);
});

it('removes device identifiers, network endpoints and proxy details from web exports', () => {
  const messages = [
    '匿名机器 ID (Sentry user.id) = hidden', 'a1'.repeat(32),
    '192.168.1.2:7890', 'https://example.org/docs', '系统代理开启', '[::1]:80',
    'proxy: private', 'pooling idle connection for host', 'fe80::2', 'host=private',
    'https://example.org/?token=private', '21:45:22 error 404',
  ];
  const logs = messages.map(message => ({
    timestamp: new Date(0), id: 'test', type: 'info' as const, message,
  }));
  expect(toWebLogExport({ logs })['instance-1'].map(entry => entry.message)).toEqual([
    '[MACHINE_ID]', '[HASH]', ...Array(9).fill('[NETWORK]'), '21:45:22 error 404',
  ]);
});

it('preserves embedded JSON types, keys, large integers and fault context', () => {
  const messages = [
    'req={"task_id":123456789,"uuid":"123456789","node_id":18446744073709551614,"nested":[{"session_id":"hidden","uid":12345678,"pwd":"hidden","server":"hidden"}]} status 404',
    'HDR 代理连接预热截屏失败', 'webhook send failed HTTP 403',
    'download https://example.org/hidden HTTP 429 retry later',
    'read C:\\hidden dir\\log.txt failed: permission denied',
    'pwd=hidden session_id=hidden ghp_hidden12345678 path:/opt/hidden',
    'server=hidden.example.net 端口 4567 已被占用',
  ];
  const logs = messages.map(message => ({
    timestamp: new Date(0), id: 'test', type: 'info' as const, message,
  }));
  const result = toWebLogExport({ logs })['instance-1'].map(entry => entry.message);
  expect(result.join('\n')).not.toMatch(/hidden|4567 已/);
  expect(result[0]).toContain('"node_id":18446744073709551614');
  const parsed = JSON.parse(result[0].slice(4, -11));
  expect(parsed.task_id).toBe(123456789);
  expect(parsed.uuid).toBe('123456789');
  expect(parsed.nested[0].uid).toBe('[UID]');
  expect(result.slice(1, 5)).toEqual([
    messages[1], messages[2], 'download [NETWORK] HTTP 429 retry later',
    'read [PATH] failed: permission denied',
  ]);
});

it('keeps window geometry without exposing window titles or class names', () => {
  const message = 'near_misses=[0x12(class="private", title="private {}", client=800x600)]';
  const log = { timestamp: new Date(0), id: 'test', type: 'info' as const, message };
  expect(toWebLogExport({ logs: [log] })['instance-1'][0].message).toBe(
    'near_misses=[0x12(class="[WINDOW]", title="[WINDOW]", client=800x600)]',
  );
});

it.each(boundaryCases)('uses shared word boundaries for %s', (message, expected) => {
  const log = { timestamp: new Date(0), id: 'test', type: 'info' as const, message };
  expect(toWebLogExport({ logs: [log] })['instance-1'][0].message).toBe(expected);
});

it('redacts starCode, star_code, 星空码, and author/game UID fields in embedded JSON while keeping benign logs', () => {
  const messages = [
    'payload={"starCode":"AB12CD34","star_code":"XY98ZW76","publish_star_code":"ASIA-AB12CD34","星空码":"TEST1234","author_uid":"123456789","gameUid":"987654321","uuid":"123456789"}',
    '星空码：输入框为空，优先使用键盘逐位输入。',
  ];
  const logs = messages.map((message) => ({
    timestamp: new Date(0),
    id: 'test',
    type: 'info' as const,
    message,
  }));
  const [jsonLine, benignLine] = toWebLogExport({ logs })['instance-1'].map((e) => e.message);
  expect(jsonLine).not.toMatch(/AB12CD34|XY98ZW76|TEST1234|987654321/);
  const parsed = JSON.parse(jsonLine.slice('payload='.length));
  expect(parsed).toEqual({
    starCode: '[REDACTED]',
    star_code: '[REDACTED]',
    publish_star_code: '[REDACTED]',
    星空码: '[REDACTED]',
    author_uid: '[UID]',
    gameUid: '[UID]',
    uuid: '123456789',
  });
  expect(benignLine).toBe('星空码：输入框为空，优先使用键盘逐位输入。');
});
