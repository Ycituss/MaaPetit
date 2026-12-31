/**
 * 统一日志服务
 * 基于 loglevel 实现，支持模块化日志、日志级别控制、文件日志
 */

import log from 'loglevel';
import {
  buildClientConfigSnapshot,
  type ClientConfigDiagnosticSnapshot,
  formatDiagnosticSnapshotLines,
} from './diagnosticContext';
import {
  type FileLogFsAdapter,
  FileLogWriter,
  type FileLoggerStatus,
  type FlushFileLogsResult,
} from './fileLogWriter';
import {
  formatLocalDateTime,
  formatLogArg,
  formatLogLine,
} from './logFormatter';
import { getDebugDir, isTauri as checkTauri } from './paths';

// 日志级别类型
export type LogLevel = 'trace' | 'debug' | 'info' | 'warn' | 'error' | 'silent';

// 根据环境设置默认日志级别
const isDev = import.meta.env.DEV;
const defaultLevel: LogLevel = isDev ? 'trace' : 'debug';

// 在 loglevel 接管前捕获原生 console，供文件日志诊断通道使用，避免与自定义 factory 递归。
const nativeConsoleLog: (...data: unknown[]) => void =
  typeof console !== 'undefined' && typeof console.log === 'function'
    ? console.log.bind(console)
    : () => {};
const nativeConsoleWarn: (...data: unknown[]) => void =
  typeof console !== 'undefined' && typeof console.warn === 'function'
    ? console.warn.bind(console)
    : () => {};

type LoglevelNumber = 0 | 1 | 2 | 3 | 4 | 5;
type LoggingMethodFactory = (
  methodName: 'trace' | 'debug' | 'info' | 'warn' | 'error',
  logLevel: LoglevelNumber,
  loggerName: string | symbol,
) => (...args: unknown[]) => void;

const tauriEnabled = checkTauri();

function createFileLogFsAdapter(): FileLogFsAdapter {
  return {
    getDebugDir,
    async windowLabel() {
      const { getCurrentWindow } = await import('@tauri-apps/api/window');
      return getCurrentWindow().label;
    },
    async exists(path) {
      const { exists } = await import('@tauri-apps/plugin-fs');
      return exists(path);
    },
    async mkdir(path, options) {
      const { mkdir } = await import('@tauri-apps/plugin-fs');
      await mkdir(path, options);
    },
    async rename(from, to) {
      const { rename } = await import('@tauri-apps/plugin-fs');
      await rename(from, to);
    },
    async readDir(path) {
      const { readDir } = await import('@tauri-apps/plugin-fs');
      return readDir(path);
    },
    async writeTextFile(path, content, options) {
      const { writeTextFile } = await import('@tauri-apps/plugin-fs');
      await writeTextFile(path, content, options);
    },
  };
}

const fileWriter = new FileLogWriter({
  enabled: tauriEnabled,
  fs: tauriEnabled ? createFileLogFsAdapter() : undefined,
  onDiagnostic: (diagnostic) => {
    nativeConsoleWarn(
      '[Logger] File log diagnostic:',
      diagnostic.phase,
      diagnostic.kind,
      diagnostic.message,
      diagnostic.error,
    );
  },
});

export function flushFileLogs(timeoutMs = 1500): Promise<FlushFileLogsResult> {
  return fileWriter.flush(timeoutMs);
}

export function getFileLoggerStatus(): FileLoggerStatus {
  return fileWriter.getStatus();
}

let pageLeaveFlushRegistered = false;

function registerPageLeaveFlush(): void {
  if (pageLeaveFlushRegistered) return;
  if (typeof window === 'undefined' || typeof document === 'undefined') return;
  pageLeaveFlushRegistered = true;

  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') void flushFileLogs(1500);
  });
  window.addEventListener('pagehide', () => {
    void flushFileLogs(1500);
  });
  window.addEventListener('beforeunload', () => {
    void flushFileLogs(1500);
  });
}

function buildSessionEnvironmentSnapshot(): ClientConfigDiagnosticSnapshot {
  let timezone: string | undefined;
  try {
    timezone = Intl.DateTimeFormat().resolvedOptions().timeZone;
  } catch {
    /* ignore */
  }

  return buildClientConfigSnapshot({
    clientVersion: typeof __MXU_VERSION__ === 'undefined' ? undefined : __MXU_VERSION__,
    mode: import.meta.env.DEV ? 'dev' : 'prod',
    locale: typeof navigator === 'undefined' ? undefined : navigator.language,
    timezone,
    currentLogFile: fileWriter.getStatus().logFileName,
  });
}

// 配置根日志器
log.setLevel(defaultLevel);

// 在覆盖前捕获默认 factory，避免自定义 factory 递归调用自身。
const originalFactory = log.methodFactory;

// 根日志器与模块日志器共用同一套控制台 + 文件输出逻辑。
function createLogMethodFactory(isRoot: boolean): LoggingMethodFactory {
  return (methodName, logLevel, loggerName) => {
    const rawMethod = originalFactory(methodName, logLevel, loggerName);

    return (...args: unknown[]) => {
      const now = new Date();
      const timestamp = formatLocalDateTime(now, 'time');
      const moduleName = isRoot ? '' : String(loggerName);
      const prefix = moduleName ? `[${timestamp}][${moduleName}]` : `[${timestamp}]`;
      rawMethod(prefix, ...args);

      if (fileWriter.canAcceptLogs()) {
        fileWriter.enqueue(
          methodName,
          formatLogLine(now, methodName, isRoot ? undefined : loggerName, args),
        );
      }
    };
  };
}

log.methodFactory = createLogMethodFactory(true);

// 重新应用配置以激活自定义 factory
log.setLevel(log.getLevel());

// 仅在 Tauri 环境启动文件日志；浏览器 / Node 环境保持纯控制台行为。
if (tauriEnabled) {
  void fileWriter.startInit().then(() => {
    if (fileWriter.getStatus().state !== 'ready') return;
    nativeConsoleLog('[Logger] File logger initialized, logs dir:', fileWriter.getStatus().logsDir);
    const snapshot = buildSessionEnvironmentSnapshot();
    fileWriter.enqueue(
      'info',
      formatLogLine(new Date(), 'info', 'Logger', [
        `Session started: ${formatDiagnosticSnapshotLines(snapshot).join('; ')}`,
      ]),
    );
  });
  registerPageLeaveFlush();
}

/**
 * 创建模块专用日志器
 * @param moduleName 模块名称
 * @param level 可选的日志级别（默认继承根日志器级别）
 */
export function createLogger(moduleName: string, level?: LogLevel) {
  const logger = log.getLogger(moduleName);

  logger.methodFactory = createLogMethodFactory(false);
  logger.setLevel(level ?? log.getLevel());
  return logger;
}

export function getCurrentLogFileName(): string | null {
  return fileWriter.getStatus().logFileName;
}

// 预创建常用模块的日志器
export const loggers = {
  obsyc: createLogger('OBSYC'),
  config: createLogger('Config'),
  device: createLogger('Device'),
  task: createLogger('Task'),
  ui: createLogger('UI'),
  app: createLogger('App'),
  telemetry: createLogger('Telemetry'),
};

/**
 * 记录白名单客户端配置摘要。用于配置加载完成后的单文件排障上下文。
 */
export function logClientDiagnosticContext(
  snapshot: ClientConfigDiagnosticSnapshot | string,
): void {
  const text =
    typeof snapshot === 'string' ? snapshot : formatDiagnosticSnapshotLines(snapshot).join('; ');
  if (!text) return;
  loggers.app.info('Client runtime context:', text);
}

export type {
  FileLogDiagnostic,
  FileLoggerState,
  FileLoggerStatus,
  FileLogSeverity,
  FlushFileLogsResult,
} from './fileLogWriter';

export { formatLogArg };

// 默认导出根日志器
export default log;
