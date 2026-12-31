/**
 * 路径工具函数
 * 统一管理应用数据目录的获取
 */

// 目录常量
const DIR_DEBUG = 'debug';
const DIR_CONFIG = 'config';
const DIR_CACHE = 'cache';

// 检测是否在 Tauri 环境中
export const isTauri = () => {
  return typeof window !== 'undefined' && '__TAURI__' in window;
};

// ============ 平台判断（唯一入口，避免各处重复写 UA 正则） ============

/**
 * 当前 WebView 所在平台。
 *
 * 优先使用后端上报的真实 OS（`backendOS`），因为远程 Web UI 可能由异构系统的浏览器打开，
 * 此时 `navigator.userAgent` 描述的是浏览器所在机器而不是后端。后端尚未填充时
 * （启动早期、纯前端 dev 预览）回退到 `userAgent` / `platform` 匹配。
 *
 * 注意：本函数不要在此模块里直接 import store —— 那会造成 `store → paths → store` 的循环依赖。
 * 调用方若已经拿到 `backendOS`，请传给 `isLinuxOS()` 之类的纯函数判断。
 */
export function detectPlatform(os?: string): 'windows' | 'macos' | 'linux' | 'unknown' {
  // 顺序要紧：`darwin` 里含有 `win`，先判 Windows 会把 macOS 认成 Windows。
  // 因此 macOS 的判据一律排在 Windows 之前。
  const source = os ? os.toLowerCase() : '';
  if (source) {
    if (source === 'macos' || source.includes('darwin') || source.includes('mac')) return 'macos';
    if (source.includes('win')) return 'windows';
    if (source.includes('linux')) return 'linux';
    return 'unknown';
  }
  if (typeof navigator === 'undefined') return 'unknown';
  const ua = `${navigator.platform} ${navigator.userAgent}`.toLowerCase();
  if (ua.includes('mac')) return 'macos';
  if (ua.includes('win')) return 'windows';
  if (ua.includes('linux')) return 'linux';
  return 'unknown';
}

/** 是否 Linux。`os` 传入后端上报的 `backendOS` 时以它为准。 */
export const isLinuxOS = (os?: string) => detectPlatform(os) === 'linux';

/** 是否 Windows。 */
export const isWindowsOS = (os?: string) => detectPlatform(os) === 'windows';

/**
 * 当前是否为 Wayland 会话。
 *
 * 只在需要判断「全局快捷键 / 屏幕捕获等 X11-only 能力能不能用」时使用。
 * 通过 `navigator.userAgent` 判断不可靠，这里改为读 Tauri 注入到前端的会话提示：
 * 后端启动时若检测到 `XDG_SESSION_TYPE=wayland` 或存在 `WAYLAND_DISPLAY`，
 * 会把它写进 `window.__OBSYC_SESSION__`。
 * 无法判断时返回 `false`（宁可假设 X11 也不误报不可用）。
 */
export const isWaylandSession = (): boolean => {
  if (typeof window === 'undefined') return false;
  const injected = (window as unknown as { __OBSYC_SESSION__?: { type?: string } })
    .__OBSYC_SESSION__;
  if (injected?.type) return injected.type.toLowerCase() === 'wayland';
  return false;
};

// 缓存数据目录路径
let cachedDataPath: string | null = null;

/**
 * 获取应用数据目录
 * - macOS: ~/Library/Application Support/MXU/
 * - Windows/Linux: exe 所在目录
 *
 * 结果会被缓存，多次调用不会重复请求
 */
export async function getDataPath(): Promise<string> {
  if (cachedDataPath) return cachedDataPath;

  if (!isTauri()) {
    cachedDataPath = '.';
    return cachedDataPath;
  }

  try {
    const { invoke } = await import('@tauri-apps/api/core');
    cachedDataPath = await invoke<string>('get_data_dir');
    return cachedDataPath;
  } catch {
    // A transient desktop lookup failure must be retryable on the next scan.
    return '.';
  }
}

/**
 * 规范化路径分隔符并移除尾部斜杠
 */
export function normalizePath(path: string): string {
  return path.replace(/\\/g, '/').replace(/\/$/, '');
}

/**
 * 拼接路径
 */
export function joinPath(base: string, ...parts: string[]): string {
  const normalizedBase = normalizePath(base);
  const normalizedParts = parts.map((p) => p.replace(/^\/+|\/+$/g, ''));
  return [normalizedBase, ...normalizedParts].filter(Boolean).join('/');
}

// ============ 常用目录快捷获取 ============

/**
 * 获取日志目录路径 (debug)
 */
export async function getDebugDir(): Promise<string> {
  const base = await getDataPath();
  return joinPath(base, DIR_DEBUG);
}

/**
 * 获取配置目录路径 (config)
 */
export async function getConfigDir(): Promise<string> {
  const base = await getDataPath();
  return joinPath(base, DIR_CONFIG);
}

/**
 * 获取缓存目录路径 (cache)
 */
export async function getCacheDir(): Promise<string> {
  const base = await getDataPath();
  return joinPath(base, DIR_CACHE);
}

/**
 * 从完整路径中提取文件名（进程名）
 */
export function getProcessNameFromPath(path: string): string {
  return path.split(/[/\\]/).pop() || path;
}

/**
 * 打开指定目录（仅 Tauri 环境有效）
 */
export async function openDirectory(dirPath: string): Promise<void> {
  if (!isTauri()) return;
  const { openPath } = await import('@tauri-apps/plugin-opener');
  await openPath(dirPath);
}
