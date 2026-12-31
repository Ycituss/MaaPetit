/**
 * 排障环境快照：以纯白名单方式采集并格式化系统环境与客户端配置。
 *
 * 严禁序列化原始配置对象。所有字段都必须在这里显式挑选，因此 CDK、GitHub PAT、
 * 密码、代理地址、Webhook / QQ Bot 凭据、含用户名的本地路径、ADB 地址、
 * 窗口标题与自定义实例名不会进入日志或导出清单。
 */

import { parseTree, type Node as JsonNode, type ParseError } from 'jsonc-parser';
import exportPrivacy from './exportPrivacy.json';
import type { LogEntry } from '@/stores/types';
import type { ExternalNotificationSettings } from '@/types/config';
import type { ProjectInterface } from '@/types/interface';
import type { FileLoggerStatus } from './fileLogWriter';

export interface ClientConfigSnapshotInput {
  projectName?: string;
  projectVersion?: string;
  clientVersion?: string;
  mode?: string;
  obsycfwVersion?: string | null;
  os?: string;
  osVersion?: string;
  arch?: string;
  tauriVersion?: string;
  elevated?: boolean;
  webview2Mode?: 'system' | 'bundled' | 'n/a' | 'unknown';
  locale?: string;
  uiLanguage?: string;
  timezone?: string;
  autostartEnabled?: boolean;
  launchedByAutostart?: boolean;
  quitAfterRun?: boolean;
  autoRunOnLaunch?: boolean;
  autoStartConfigured?: boolean;
  projectInterface?: ProjectInterface | null;
  activeInstance?: { controllerName?: string; resourceName?: string } | null;
  instances?: Array<{ controllerName?: string }>;
  updateChannel?: string;
  autoUpdate?: boolean;
  proxyUrl?: string;
  tcpCompatMode?: boolean;
  hdrCaptureMode?: string;
  hdrBrightness?: number;
  minimizeToTray?: boolean;
  releaseWindowWhenIdle?: boolean;
  webServerEnabled?: boolean;
  allowLanAccess?: boolean;
  logRetentionDays?: number;
  devMode?: boolean;
  externalNotification?: ExternalNotificationSettings | null;
  logFileStatus?: FileLoggerStatus | null;
  currentLogFile?: string | null;
  integrityStatus?: string;
  integritySummary?: string;
}

export interface ClientConfigSnapshotEntry {
  key: string;
  value: string;
}

export interface ClientConfigDiagnosticSnapshot {
  entries: ClientConfigSnapshotEntry[];
}

/** 与 Rust `ExportClientContext` 对齐的可选载荷。 */
export interface ExportClientContextPayload {
  clientVersion?: string;
  obsycfwVersion?: string;
  currentLogFile?: string;
  locale?: string;
  timezone?: string;
  fileLoggerStatus?: string;
  summaryLines: string[];
}

function singleLine(value: string): string {
  return value.replace(/[\r\n]+/g, ' ').trim().slice(0, 200);
}

function controllerType(
  projectInterface: ProjectInterface | null | undefined,
  name: string | undefined,
): string | undefined {
  if (!name || !projectInterface) return undefined;
  return projectInterface.controller.find((controller) => controller.name === name)?.type;
}

function resourceName(
  projectInterface: ProjectInterface | null | undefined,
  name: string | undefined,
): string | undefined {
  if (!name || !projectInterface) return undefined;
  return projectInterface.resource.find((resource) => resource.name === name)?.name;
}

function proxyScheme(url: string | undefined): 'none' | 'http' | 'https' | 'socks5' | 'other' {
  const trimmed = url?.trim();
  if (!trimmed) return 'none';
  try {
    const scheme = new URL(trimmed).protocol.replace(':', '').toLowerCase();
    return scheme === 'http' || scheme === 'https' || scheme === 'socks5' ? scheme : 'other';
  } catch {
    return 'other';
  }
}

function notificationSummary(
  settings: ExternalNotificationSettings | null | undefined,
): string {
  if (!settings || settings.delivery?.enable !== true) return 'disabled';
  const counts: Record<string, number> = {};
  for (const config of settings.configs ?? []) {
    const type = String(config.type).replace(/[^A-Za-z0-9]/g, '') || 'unknown';
    counts[type] = (counts[type] ?? 0) + 1;
  }
  const parts = Object.keys(counts)
    .sort()
    .map((type) => `${type}×${counts[type]}`);
  return parts.length > 0 ? `enabled=true (${parts.join(', ')})` : 'enabled=true';
}

function fileLoggerSummary(status: FileLoggerStatus | null | undefined): string | undefined {
  if (!status) return undefined;
  const parts = [
    `state=${status.state}`,
    `writtenLines=${status.writtenLines}`,
    `writtenBatches=${status.writtenBatches}`,
    `droppedCount=${status.droppedCount}`,
  ];
  if (status.retryCount > 0) parts.push(`retryCount=${status.retryCount}`);
  if (status.lastDiagnostic) {
    // 只保留阶段与分类，不带原始错误信息（可能包含路径）。
    const attempt = status.lastDiagnostic.attempt
      ? `#${status.lastDiagnostic.attempt}`
      : '';
    parts.push(`lastDiagnostic=${status.lastDiagnostic.phase}:${status.lastDiagnostic.kind}${attempt}`);
  }
  return parts.join(' ');
}

/**
 * 纯函数：把已采集的白名单字段整理成固定顺序的快照。
 */
export function buildClientConfigSnapshot(
  input: ClientConfigSnapshotInput = {},
): ClientConfigDiagnosticSnapshot {
  const entries: ClientConfigSnapshotEntry[] = [];
  const push = (key: string, value: unknown) => {
    if (value === undefined || value === null) return;
    const text = typeof value === 'string' ? singleLine(value) : String(value);
    if (!text) return;
    entries.push({ key, value: text });
  };

  const projectInterface = input.projectInterface ?? null;

  push('projectName', input.projectName ?? projectInterface?.name);
  push('projectVersion', input.projectVersion ?? projectInterface?.version);
  push('clientVersion', input.clientVersion);
  push('mode', input.mode);
  push('obsycfwVersion', input.obsycfwVersion);

  push('os', input.os);
  push('osVersion', input.osVersion);
  push('arch', input.arch);
  push('tauriVersion', input.tauriVersion);
  push('elevated', input.elevated);
  push('webview2Mode', input.webview2Mode);
  push('locale', input.locale);
  push('uiLanguage', input.uiLanguage);
  push('timezone', input.timezone);

  push('autostartEnabled', input.autostartEnabled);
  push('launchedByAutostart', input.launchedByAutostart);
  push('quitAfterRun', input.quitAfterRun);
  push('autoRunOnLaunch', input.autoRunOnLaunch);
  push('autoStartConfigured', input.autoStartConfigured);

  const activeType = controllerType(projectInterface, input.activeInstance?.controllerName);
  push('activeControllerType', activeType);
  push(
    'activeResourceName',
    resourceName(projectInterface, input.activeInstance?.resourceName),
  );

  const instances = input.instances ?? [];
  if (instances.length > 0) {
    push('instanceCount', instances.length);
    const counts: Record<string, number> = {};
    for (const instance of instances) {
      const type = controllerType(projectInterface, instance.controllerName) ?? 'unknown';
      counts[type] = (counts[type] ?? 0) + 1;
    }
    push(
      'controllerCounts',
      Object.keys(counts)
        .sort()
        .map((type) => `${type}×${counts[type]}`)
        .join(', '),
    );
  }

  push('updateChannel', input.updateChannel);
  push('autoUpdate', input.autoUpdate);
  push('proxyScheme', input.proxyUrl === undefined ? undefined : proxyScheme(input.proxyUrl));
  push('tcpCompatMode', input.tcpCompatMode);
  push('hdrCaptureMode', input.hdrCaptureMode);
  push('hdrBrightness', input.hdrBrightness);
  push('minimizeToTray', input.minimizeToTray);
  push('releaseWindowWhenIdle', input.releaseWindowWhenIdle);
  push('webServerEnabled', input.webServerEnabled);
  push('allowLanAccess', input.allowLanAccess);
  push('logRetentionDays', input.logRetentionDays);
  push('devMode', input.devMode);
  if (input.externalNotification !== undefined) {
    push('externalNotification', notificationSummary(input.externalNotification));
  }

  push('currentLogFile', input.currentLogFile ?? input.logFileStatus?.logFileName);
  push('fileLoggerStatus', fileLoggerSummary(input.logFileStatus));
  push('integrityStatus', input.integrityStatus);
  push('integritySummary', input.integritySummary);

  return { entries };
}

/**
 * 供 `export-manifest.txt` 与会话日志复用：固定顺序的 `key: value` 行。
 */
export function formatDiagnosticSnapshotLines(
  snapshot: ClientConfigDiagnosticSnapshot,
): string[] {
  return snapshot.entries.map(({ key, value }) => `${key}: ${value}`);
}

/**
 * 这些字段已经由 `export-manifest.txt` 的 [Environment] / [Client context] 单独展示，
 * Snapshot 中不再重复。
 */
const EXPORT_TOP_LEVEL_KEYS = new Set([
  'os',
  'osVersion',
  'arch',
  'tauriVersion',
  'clientVersion',
  'elevated',
  'webview2Mode',
  'autostartEnabled',
  'launchedByAutostart',
  'quitAfterRun',
  'locale',
  'timezone',
  'currentLogFile',
  'fileLoggerStatus',
  'obsycfwVersion',
  'integrityStatus',
  'integritySummary',
]);

export function toExportClientContext(
  snapshot: ClientConfigDiagnosticSnapshot,
): ExportClientContextPayload {
  const values = new Map(snapshot.entries.map(({ key, value }) => [key, value] as const));
  return {
    clientVersion: values.get('clientVersion'),
    obsycfwVersion: values.get('obsycfwVersion'),
    currentLogFile: values.get('currentLogFile'),
    locale: values.get('locale'),
    timezone: values.get('timezone'),
    fileLoggerStatus: values.get('fileLoggerStatus'),
    summaryLines: formatDiagnosticSnapshotLines({
      entries: snapshot.entries.filter(({ key }) => !EXPORT_TOP_LEVEL_KEYS.has(key)),
    }),
  };
}

// Use the same ordered substitutions as desktop, without reading local account state.
const fields = Object.entries(exportPrivacy.fields).map(([label, pattern]) =>
  [new RegExp('^(?:' + pattern + ')$', 'i'), label] as const);
const substitutions = exportPrivacy.text.map(([pattern, label]) =>
  [new RegExp(pattern, 'gi'), label] as const);
const hostPort = new RegExp(exportPrivacy.hostPort, 'gi');
const diagnosticLocation = new RegExp(exportPrivacy.diagnosticLocation, 'i');
const pathStart = new RegExp(exportPrivacy.path, 'i');
const windowAttribute = new RegExp(exportPrivacy.window, 'gi');
const reason = new RegExp(exportPrivacy.reason, 'i');

function cleanText(input: string) {
  let text = input;
  for (const [pattern, label] of substitutions) text = text.replace(pattern, label);
  let result = '';
  text = text.replace(hostPort, match => diagnosticLocation.test(match) ? match : '[NETWORK]');
  for (let hit = pathStart.exec(text); hit; hit = pathStart.exec(text)) {
    const prefix = hit[1] ?? hit[2];
    result += text.slice(0, hit.index) + prefix + '[PATH]';
    const tail = text.slice(hit.index + hit[0].length);
    const quote = prefix === '"' || prefix === "'" ? tail.indexOf(prefix) : -1;
    const end = quote >= 0 ? quote : tail.search(reason);
    text = end < 0 ? '' : tail.slice(end);
  }
  return result + text;
}

// Keep numeric lexemes intact, including framework IDs beyond JS safe integers.
function cleanNode(node: JsonNode, source: string): string {
  if (node.type === 'object') {
    const seen = new Set<string>();
    const properties = (node.children ?? []).map(property => {
      const [key, value] = property.children!;
      const base = cleanText(key.value);
      let name = base;
      for (let i = 1; seen.has(name); i++) name = base + '_' + i;
      seen.add(name);
      const mask = fields.find(([rule]) => rule.test(key.value))?.[1];
      return JSON.stringify(name) + ':' + (mask ? JSON.stringify(mask) : cleanNode(value, source));
    });
    return '{' + properties.join(',') + '}';
  }
  if (node.type === 'array') {
    return '[' + (node.children ?? []).map(child => cleanNode(child, source)).join(',') + ']';
  }
  if (node.type === 'string') return JSON.stringify(cleanText(node.value));
  return source.slice(node.offset, node.offset + node.length);
}

function publicLogMessage(raw: string) {
  const message = raw.replace(windowAttribute, '$1"[WINDOW]"');
  // Parse complete JSON records and objects embedded in framework log lines.
  let output = '';
  let last = 0;
  const start = /\{\s*"|^\s*\[|\[\s*["{]/g;
  for (let match = start.exec(message); match; match = start.exec(message)) {
    const offset = match.index;
    let quoted = false;
    let depth = 0;
    let i = offset;
    for (; i < message.length; i++) {
      const c = message[i];
      if (quoted && c === '\\') i++;
      else if (c === '"') quoted = !quoted;
      else if (!quoted && (c === '{' || c === '[')) depth++;
      else if (!quoted && (c === '}' || c === ']') && --depth === 0) break;
      if (depth > 100) return '[REDACTED]';
    }
    if (i >= message.length) break;
    const fragment = message.slice(offset, i + 1);
    const errors: ParseError[] = [];
    const node = parseTree(fragment, errors, { disallowComments: true });
    if (!node || errors.length) continue;
    output += cleanText(message.slice(last, offset)) + cleanNode(node, fragment);
    last = start.lastIndex = i + 1;
  }
  return output + cleanText(message.slice(last));
}

export function toWebLogExport(logs: Record<string, LogEntry[]>) {
  return Object.fromEntries(Object.values(logs).map((entries, index) => [
    `instance-${index + 1}`,
    entries.map(({ timestamp, type, message }) => ({
      timestamp,
      type,
      message: publicLogMessage(message),
    })),
  ]));
}
