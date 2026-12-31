import type { ConfigEvent } from '@/types/configEvent';
import type { OpenConfigResponse, SaveConfigResult } from '@/utils/lockedSecrets';
import { apiPost, command, commitConfig, importHostConfig, query } from '@/utils/hostClient';
import type { MxuConfig } from '@/types/config';
import { defaultConfig, isValidMxuConfig } from '@/types/config';
import { loggers } from '@/utils/logger';
import { parseJsonc, parseJsoncStrict } from '@/utils/jsonc';
import { joinPath, isTauri, getCacheDir } from '@/utils/paths';

const log = loggers.config;

// Keep the existing service export for callers outside this module.
export type { ConfigEvent };

let client: string | undefined;
let sequence = 0;

export function needsConfigRefresh(event?: ConfigEvent): boolean {
  return !event || (event.revision > revision && !(client && event.change?.startsWith(client + ':')));
}

// 配置文件子目录
const CONFIG_DIR = 'config';
const BACKUP_SUBDIR = 'config_backup';
/** 同一目标配置路径的串行写入队列，防止并发保存互踩临时文件或旧快照反盖新配置 */
const _saveQueues = new Map<string, Promise<unknown>>();
let revision = 0;

/** Read after flushing pending edits to bind the run to acknowledged settings. */
export function configRevision(): number {
  return revision;
}
let degraded = false;

/** A metadata-only write can advance our base only if no other edit intervened. */
export function acceptCredential(revisionWritten: number): void {
  if (revisionWritten === revision + 1) revision = revisionWritten;
}

function acceptSnapshot(snapshot: OpenConfigResponse & { revision: number }) {
  revision = snapshot.revision;
  degraded = !!snapshot.lockedSecrets?.length || !!snapshot.storeError;
  return { ...snapshot, lockedSecrets: snapshot.lockedSecrets ?? [] };
}


/** Shared by regular saves and the page-unload beacon. */
export function configChange(config: MxuConfig) {
  client ??= Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, '0')).join('');
  return { revision, config, change: client + ':' + (++sequence).toString(16) };
}
/**
 * 备份池保留份数。
 *
 * 按份数而非按天数裁剪：按天数会在长期不使用后把备份池清空到 0 份，
 * 而自愈完全依赖这个池里还有候选可用。
 */
const BACKUP_KEEP_COUNT = 10;

/**
 * 配置备份里不能保留 MirrorChyan CDK / GitHub Token（明文、可逆密文或末四位），
 * 否则用户清空凭据后仍可能从历史备份里恢复出来。
 * 完整凭据由 Rust `CredentialService` 存入操作系统凭据库，备份只保留普通设置。
 */
const CREDENTIAL_BACKUP_KEYS = new Set([
  'cdk',
  'cdkEncrypted',
  'cdkLast4',
  'cdkConfigured',
  'githubPat',
  'githubPatEncrypted',
  'githubPatLast4',
  'githubPatConfigured',
]);

function stripCredentialFields(value: unknown, parent = ''): boolean {
  if (Array.isArray(value)) {
    let changed = false;
    for (const item of value) {
      if (stripCredentialFields(item, parent)) changed = true;
    }
    return changed;
  }
  if (!value || typeof value !== 'object') return false;

  let changed = false;
  const record = value as Record<string, unknown>;
  for (const key of Object.keys(record)) {
    const field = record[key];
    const emptyString = field === '';
    const protectedValue = typeof field === 'string' && field.startsWith('enc:v2:');
    const sensitive =
      parent === 'encryptedValues' ||
      ['appSecret', 'sendKey', 'botToken', 'chatId', 'messageThreadId', 'deviceKey', 'headers', 'body', 'args'].includes(key) ||
      (key === 'url' && (parent !== 'proxy' || String(field).includes('@')));
    if (key === 'externalNotification' && field && typeof field === 'object') {
      const notification = field as Record<string, unknown>;
      if (Array.isArray(notification.configs)) {
        const kept = notification.configs.filter((channel) => channel?.type !== 'legacyWebhook');
        if (kept.length !== notification.configs.length) {
          notification.configs = kept;
          if (!kept.length && notification.delivery && typeof notification.delivery === 'object') {
            Object.assign(notification.delivery, { enable: false });
          }
          changed = true;
        }
      }
    }
    if (
      key === 'runResultWebhook'
      || CREDENTIAL_BACKUP_KEYS.has(key)
      || (sensitive && !emptyString && !protectedValue)
    ) {
      delete record[key];
      // A restored target must not send to the whole chat after losing its topic.
      if (record.type === 'telegram' && key === 'messageThreadId') record.enabled = false;
      changed = true;
    } else if (stripCredentialFields(record[key], key)) {
      changed = true;
    }
  }
  return changed;
}

/**
 * 返回脱敏后的备份 JSON；无法解析（包括 JSONC 解析失败）时返回 null。
 *
 * 调用方必须把 null 视为“不能安全脱敏”，跳过该备份的写入/保留，而不是把
 * 原始内容写回备份池——否则含注释的旧配置可能把 CDK/PAT 原样带进备份。
 */
export function sanitizeCredentialBackup(content: string): string | null {
  let parsed: unknown;
  try {
    parsed = parseJsoncStrict(content, 'config backup');
  } catch {
    return null;
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null;

  stripCredentialFields(parsed);
  // 重新序列化而不是返回原文：原文里的 JSONC 注释同样可能夹带 CDK/PAT，
  // 备份只需要配置值，不需要注释。
  return JSON.stringify(parsed, null, 2);
}

/**
 * 清理备份池中已有的凭据字段。启动时和保存配置后各执行一次，
 * 覆盖旧版本留下的明文/密文备份，以及用户刚清空凭据的场景。
 */
export async function scrubCredentialFieldsFromBackups(projectName?: string): Promise<void> {
  if (!isTauri()) return;

  try {
    const backups = await listBackupsNewestFirst(projectName);
    if (backups.length === 0) return;

    const { readTextFile, writeTextFile } = await import('@tauri-apps/plugin-fs');
    for (const backup of backups) {
      try {
        const content = await readTextFile(backup.path);
        const sanitized = sanitizeCredentialBackup(content);
        if (sanitized === null) {
          log.warn(`备份配置无法安全脱敏，跳过清理: ${backup.name}`);
          continue;
        }
        if (sanitized !== content) {
          await writeTextFile(backup.path, sanitized);
          log.info(`已清理备份中的凭据字段: ${backup.name}`);
        }
      } catch (err) {
        log.warn(`清理备份失败（忽略）: ${backup.path}`, err);
      }
    }
  } catch (err) {
    // 清理失败不能阻止配置加载或保存
    log.warn('清理配置备份中的凭据字段失败（忽略）:', err);
  }
}

/** 配置损坏后的自愈结果，供 UI 提示用户 */
export interface ConfigRecoveryNotice {
  kind: 'restored' | 'reset';
  /** kind 为 restored 时，被采用的那份备份的时间（用于展示） */
  backupTime?: string;
}

/**
 * 判断读到的配置内容是否已损坏。
 *
 * 断电 / 蓝屏后 NTFS 会保留文件长度但把数据读成全 0（文件大小走 journal 落了盘，
 * 数据没落盘）。NUL 是合法 UTF-8，`readTextFile` 不会失败，`parseJsonc` 也只打警告，
 * 所以这种「等长全零」必须显式识别出来。
 */
function isCorruptContent(content: string): boolean {
  return content.replace(/[\0\s]/g, '') === '';
}

/** 生成配置文件名 */
function getConfigFileName(projectName?: string): string {
  return projectName ? `mxu-${projectName}.json` : 'mxu.json';
}

/** 获取配置文件完整路径（同步版本，用于已知 dataPath 的场景） */
function getConfigPathSync(dataPath: string, projectName?: string): string {
  return joinPath(dataPath || '.', CONFIG_DIR, getConfigFileName(projectName));
}

/**
 * 从文件加载配置
 * @param basePath 基础路径（exe 所在目录）
 * @param projectName 项目名称（来自 interface.json 的 name 字段）
 */
export async function loadConfig(basePath: string, projectName?: string, options?: { allowFallback?: boolean }): Promise<OpenConfigResponse> {
  try {
    const snapshot = await fetchSnapshot();
    return acceptSnapshot(snapshot);
  } catch (error) {
    if (options?.allowFallback === false || isTauri() || !import.meta.env.DEV) throw error;
    // 回退：尝试从 public 目录加载（纯前端开发预览模式）
    try {
      const fileName = getConfigFileName(projectName);
      const fetchPath =
        basePath === '' ? `/${CONFIG_DIR}/${fileName}` : `${basePath}/${CONFIG_DIR}/${fileName}`;
      const response = await fetch(fetchPath);
      if (response.ok) {
        const contentType = response.headers.get('content-type');
        if (contentType?.includes('application/json')) {
          const content = await response.text();
          const config = parseJsonc<MxuConfig>(content, fetchPath);
          if (isValidMxuConfig(config)) {
            log.info('配置加载成功（浏览器环境静态文件）');
            return { config, lockedSecrets: [] };
          }
        }
      }
    } catch {
      // 浏览器环境加载失败是正常的
    }
  }

  return { config: defaultConfig, lockedSecrets: [] };
}

/**
 * 保存配置到文件（同一目标路径自动串行化，避免并发保存互踩临时文件或旧快照反盖新配置）
 * @param basePath 基础路径（exe 所在目录）
 * @param config 配置对象
 * @param projectName 项目名称（来自 interface.json 的 name 字段）
 */
export function saveConfig(
  basePath: string,
  config: MxuConfig,
  projectName?: string,
): Promise<SaveConfigResult> {
  const queueKey = isTauri()
    ? `tauri:${getConfigPathSync(basePath, projectName)}`
    : `web:${projectName ?? ''}`;
  const prev = _saveQueues.get(queueKey) ?? Promise.resolve();
  const current = prev
    .catch(() => undefined)
    .then(() => saveConfigInternal(basePath, config, projectName));
  const settled = current.finally(() => {
    if (_saveQueues.get(queueKey) === settled) {
      _saveQueues.delete(queueKey);
    }
  });
  _saveQueues.set(queueKey, settled);
  return current;
}

async function saveConfigInternal(
  _basePath: string,
  config: MxuConfig,
  projectName?: string,
): Promise<SaveConfigResult> {
  try {
    const body = configChange(config);
    const receipt = await commitConfig(degraded && isTauri() ? { ...body, degraded } : body);
    if (receipt.revision < revision) return { ok: true };
    revision = receipt.revision;
    degraded = !!receipt.lockedSecrets.length || !!receipt.storeError;
    return {
      ok: true,
      lockedSecrets: receipt.lockedSecrets,
      storeError: receipt.storeError,
      notificationChannelSlots: receipt.notificationChannelSlots,
    };
  } catch (error) {
    const hasChannelSecrets = config.settings.externalNotification?.configs?.some(channel => {
      switch (channel?.type) {
        case 'qqBot': return !!channel.appSecret;
        case 'customWebhook': return !!(channel.url || channel.headers || channel.body);
        case 'serverChanMax': return !!channel.sendKey;
        case 'telegram': return !!(channel.botToken || channel.chatId || channel.messageThreadId);
        case 'bark': return !!channel.deviceKey;
      }
    });
    if (hasChannelSecrets) log.error('保存含通知凭据的配置失败');
    else log.error('保存配置失败:', error);
    if (error && typeof error === 'object' && 'detail' in error) {
      const kind = error.detail;
      if (kind === 'mixedKeyRejected' || kind === 'lockedDeleteForbidden' || kind === 'staleDegradedView') {
        return { ok: false, errorKind: kind };
      }
    }
    if (error && typeof error === 'object' &&
      (('kind' in error && error.kind === 'conflict') || ('status' in error && error.status === 409))) {
      // Let the store finish draining its write queue before fetching the winning revision.
      setTimeout(() => window.dispatchEvent(new Event('config-conflict')), 0);
    }
    // Development preview storage is plaintext. A channel save needs the host vault.
    if (!isTauri() && import.meta.env.DEV && error instanceof TypeError && !hasChannelSecrets) {
      if (config.settings.externalNotification?.configs?.some(c => c?.type === 'telegram' || c?.type === 'bark')) {
        return { ok: false };
      }
      try {
        localStorage.setItem(projectName ? `mxu-config-${projectName}` : 'mxu-config', JSON.stringify(config));
        return { ok: true };
      } catch { return { ok: false }; }
    }
    return { ok: false };
  }
}

/**
 * 浏览器环境下从 localStorage 加载配置
 * @param projectName 项目名称（来自 interface.json 的 name 字段）
 */
export function loadConfigFromStorage(projectName?: string): MxuConfig | null {
  if (isTauri()) return null;

  try {
    const storageKey = projectName ? `mxu-config-${projectName}` : 'mxu-config';
    const stored = localStorage.getItem(storageKey);
    if (stored) {
      return JSON.parse(stored) as MxuConfig;
    }
  } catch {
    // ignore
  }
  return null;
}

function formatTimestamp(date: Date): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`;
}

export function parseBackupSuffix(filename: string): number {
  // 只把「时间戳之后的 -N」当作后缀；否则基准文件名的秒字段会被误当成后缀
  const match = /-\d{8}-\d{6}-(\d+)\.json$/.exec(filename);
  return match ? Number.parseInt(match[1], 10) : 0;
}

const BACKUP_TIMESTAMP = /(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})(?:-\d+|\.\d+)?\.json$/;

/** Display the host's local timestamp without shifting it to the browser's time zone. */
export function backupLabel(filename: string): string {
  const match = filename.match(BACKUP_TIMESTAMP);
  if (!match) return filename;
  const [, year, month, day, hour, minute, second] = match;
  return `${year}-${month}-${day} ${hour}:${minute}:${second}`;
}

function parseTimestampFromFilename(filename: string): Date | null {
  const match = filename.match(BACKUP_TIMESTAMP);
  if (!match) return null;
  return new Date(
    Number(match[1]),
    Number(match[2]) - 1,
    Number(match[3]),
    Number(match[4]),
    Number(match[5]),
    Number(match[6]),
  );
}

interface BackupEntry {
  name: string;
  path: string;
  time: Date;
}

/** 备份文件名前缀，例如 mxu-ObsycEnd- */
function getBackupPrefix(projectName?: string): string {
  return `${getConfigFileName(projectName).replace(/\.json$/, '')}-`;
}

async function getBackupDir(): Promise<string> {
  return joinPath(await getCacheDir(), BACKUP_SUBDIR);
}

/** 列出该项目的所有备份，按时间从新到旧排序 */
async function listBackupsNewestFirst(projectName?: string): Promise<BackupEntry[]> {
  const { exists, readDir } = await import('@tauri-apps/plugin-fs');

  const backupDir = await getBackupDir();
  if (!(await exists(backupDir))) return [];

  const prefix = getBackupPrefix(projectName);
  const entries = await readDir(backupDir);
  const backups: BackupEntry[] = [];

  for (const entry of entries) {
    if (!entry.name || entry.isDirectory) continue;
    if (!entry.name.startsWith(prefix)) continue;
    const time = parseTimestampFromFilename(entry.name);
    if (!time) continue;
    backups.push({ name: entry.name, path: joinPath(backupDir, entry.name), time });
  }

  backups.sort((a, b) => b.time.getTime() - a.time.getTime() || parseBackupSuffix(b.name) - parseBackupSuffix(a.name));
  return backups;
}

/** 把内容写入备份池，返回备份文件名；无法安全脱敏时返回 null 并跳过。 */
async function writeBackup(content: string, projectName?: string): Promise<string | null> {
  const { exists, writeTextFile, mkdir } = await import('@tauri-apps/plugin-fs');

  const sanitized = sanitizeCredentialBackup(content);
  if (sanitized === null) {
    log.warn('旧配置无法按 JSONC 安全脱敏，跳过本次备份');
    return null;
  }

  const backupDir = await getBackupDir();
  if (!(await exists(backupDir))) {
    await mkdir(backupDir, { recursive: true });
  }

  const backupFileName = `${getBackupPrefix(projectName)}${formatTimestamp(new Date())}.json`;
  await writeTextFile(joinPath(backupDir, backupFileName), sanitized);
  return backupFileName;
}

/** 按份数裁剪备份池，只保留最近 BACKUP_KEEP_COUNT 份 */
async function pruneBackups(projectName?: string): Promise<void> {
  const backups = await listBackupsNewestFirst(projectName);
  if (backups.length <= BACKUP_KEEP_COUNT) return;

  const { remove } = await import('@tauri-apps/plugin-fs');
  for (const stale of backups.slice(BACKUP_KEEP_COUNT)) {
    try {
      await remove(stale.path);
      log.info(`已删除旧备份: ${stale.name}`);
    } catch (err) {
      log.warn(`删除旧备份失败: ${stale.path}`, err);
    }
  }
}

/**
 * 在更新前备份配置文件到 cache/config_backup/。
 *
 * 更新是高风险操作，这里不受滚动备份的 1 天间隔限制，每次都写；
 * 多出来的同日条目由按份数裁剪消化。
 */
export async function backupConfigBeforeUpdate(
  basePath: string,
  projectName?: string,
): Promise<void> {
  if (!isTauri()) return;

  const configPath = getConfigPathSync(basePath, projectName);

  try {
    const { exists, readTextFile } = await import('@tauri-apps/plugin-fs');

    if (!(await exists(configPath))) {
      log.info('配置文件不存在，跳过备份');
      return;
    }

    const content = await readTextFile(configPath);
    if (isCorruptContent(content)) {
      log.warn('当前配置文件已损坏，跳过更新前备份');
      return;
    }

    const backupFileName = await writeBackup(content, projectName);
    if (!backupFileName) return;
    log.info(`配置文件已备份: ${backupFileName}`);

    await pruneBackups(projectName);
  } catch (error) {
    log.warn('备份配置文件失败（不影响更新流程）:', error);
  }
}

/** The host applies the portable subset, then broadcasts the new snapshot revision. */
export async function importConfiguration(config: unknown): Promise<void> {
  if (!isValidMxuConfig(config)) throw new Error('Invalid Obsyc configuration');
  await importHostConfig({ revision, config });
}

async function fetchSnapshot() {
  const snapshot = await query<OpenConfigResponse & { revision: number }>('read_config', '/config');
  if (!isValidMxuConfig(snapshot.config)) throw new Error('Invalid host configuration');
  if (snapshot.revision < revision) throw new Error('Stale configuration response');
  return snapshot;
}

/** Never advance the base revision of edits made during a read. */
export async function refreshConfiguration(apply: (config: MxuConfig, status: OpenConfigResponse) => boolean): Promise<boolean> {
  const snapshot = await fetchSnapshot();
  if (snapshot.revision < revision || !apply(snapshot.config, snapshot)) return false;
  acceptSnapshot(snapshot);
  return true;
}

/** Browser credentials are write-only. Ordinary config saves cannot overwrite them. */
export async function replaceHostProxy(url: string | null) {
  if (isTauri()) throw new Error('仅浏览器端单独保存代理');
  revision = Math.max(revision, await apiPost<number>('/updates/proxy', { revision, url }));
}

export async function resetLockedConfigSecrets(basePath: string, projectName?: string) {
  if (!isTauri()) throw new Error('仅桌面端支持重置已锁定的加密配置');
  const key = 'tauri:' + getConfigPathSync(basePath, projectName);
  await _saveQueues.get(key);
  const { change } = configChange(defaultConfig);
  revision = await command<number>('reset_locked_config_secrets', '', { revision, change });
  return acceptSnapshot(await fetchSnapshot());
}
