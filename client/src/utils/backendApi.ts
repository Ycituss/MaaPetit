import { invoke } from '@tauri-apps/api/core';
import { isTauri } from '@/utils/paths';
import { checkTransport } from './credentialTransport';

/**
 * 按地址向主机端要数据、让它做事，桌面端和浏览器写法一样。
 *
 * 浏览器走 axum HTTP 服务器 API；桌面端在同一个进程里问同一个地址（`api` 命令，见 obsyc-web 的 `inside.rs`）。
 * 只给浏览器的地址（`protected_routes!` 里 `for WebState` 的）桌面端问不到，那些事桌面端另有命令，见 `hostClient`。
 *
 * 浏览器默认走 Vite proxy（`/api`），调用 setBackendPort 后切换为直连后端。
 */

/** 后端实际端口（0 = 未设置，走相对路径/Vite proxy） */
let backendPort = 0;

/** 设置后端直连端口（从 /api/interface 的 webServerPort 获取） */
export function setBackendPort(port: number): void {
  backendPort = port;
}

export function getApiBase(): string {
  // 已探测到后端直连端口：优先使用绝对 URL。
  // 这是 tauri 生产模式的关键路径 —— tauri://localhost 下相对路径 /api 会 404
  // （tauri 不代理 /api 到后端端口），只有浏览器 dev 模式（Vite proxy）相对路径才可用。
  if (backendPort > 0) {
    const protocol = window.location.protocol === 'https:' ? 'https:' : 'http:';
    const hostname = window.location.hostname || '127.0.0.1';
    return `${protocol}//${hostname}:${backendPort}/api`;
  }

  // 浏览器 dev 模式 / 远程访问：通过代理相对路径或直连
  if (window.location.host) {
    // dev 模式（Vite proxy）或后端已在同源反代下
    return '/api';
  }

  // Fallback：直连后端（file:// 或未设置 host）
  const protocol = window.location.protocol === 'https:' ? 'https:' : 'http:';
  const hostname = window.location.hostname || '127.0.0.1';
  const port = backendPort || 12701;
  return `${protocol}//${hostname}:${port}/api`;
}

/** 桌面端的问法。没成时抛出的是主机端给的那句话，不是 Error；地址和浏览器发出的一样编码 */
function askInside<T>(method: string, path: string, body?: unknown): Promise<T> {
  const { pathname, search } = new URL(path, 'http://host');
  return invoke<T>('api', { method, address: pathname + search, body });
}

/** 安全解析 JSON 响应，204 / 空 body 时返回 undefined */
async function parseJsonSafe<T>(resp: Response): Promise<T> {
  if (resp.status === 204) return undefined as T;
  const text = await resp.text();
  if (!text) return undefined as T;
  return JSON.parse(text) as T;
}

export class ApiGetError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

/**
 * 向后端 HTTP API 发送 GET 请求
 */
export async function apiGet<T>(path: string): Promise<T> {
  if (isTauri()) return askInside<T>('GET', path);
  const url = `${getApiBase()}${path}`;
  const resp = await fetch(url);
  if (!resp.ok) {
    // Access revocation must not wait for the response body to finish streaming.
    if (resp.status === 401 || resp.status === 403) {
      void resp.body?.cancel().catch(() => {});
      throw new ApiGetError(resp.status, `API GET ${path} failed (${resp.status})`);
    }
    const text = await resp.text().catch(() => resp.statusText);
    throw new ApiGetError(resp.status, `API GET ${path} failed (${resp.status}): ${text}`);
  }
  return parseJsonSafe<T>(resp);
}

/**
 * 向后端 HTTP API 发送 PUT 请求（含 JSON body）
 */
export async function apiPut<T>(path: string, body: unknown): Promise<T> {
  if (isTauri()) return askInside<T>('PUT', path, body);
  checkTransport(path, body);
  const url = `${getApiBase()}${path}`;
  const resp = await fetch(url, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    const text = await resp.text().catch(() => resp.statusText);
    let detail: unknown;
    try {
      detail = JSON.parse(text)?.detail;
    } catch {
      // A reverse proxy can return a non-JSON error.
    }
    throw Object.assign(new Error(`API PUT ${path} failed (${resp.status}): ${text}`), {
      status: resp.status, detail,
    });
  }
  return parseJsonSafe<T>(resp);
}

/**
 * 向后端 HTTP API 发送 POST 请求（含 JSON body）
 */
export async function apiPost<T>(path: string, body?: unknown): Promise<T> {
  if (isTauri()) return askInside<T>('POST', path, body);
  checkTransport(path, body);
  const url = `${getApiBase()}${path}`;
  const resp = await fetch(url, {
    method: 'POST',
    headers: body ? { 'Content-Type': 'application/json' } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!resp.ok) {
    const text = await resp.text().catch(() => resp.statusText);
    throw Object.assign(new Error(`API POST ${path} failed (${resp.status}): ${text}`), {
      status: resp.status,
    });
  }
  return parseJsonSafe<T>(resp);
}

/**
 * 向后端 HTTP API 发送 DELETE 请求
 */
export async function apiDelete(path: string): Promise<void> {
  if (isTauri()) return void (await askInside('DELETE', path));
  const url = `${getApiBase()}${path}`;
  const resp = await fetch(url, { method: 'DELETE' });
  if (!resp.ok) {
    const text = await resp.text().catch(() => resp.statusText);
    throw new Error(`API DELETE ${path} failed (${resp.status}): ${text}`);
  }
}

