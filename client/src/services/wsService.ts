/**
 * WebSocket 服务
 *
 * 仅在浏览器（非 Tauri）环境中激活，建立与后端 /api/ws 的长连接，
 * 接收实时推送事件（Obsyc 回调、Agent 输出、配置变更等），
 * 通过订阅 API 将事件分发给各消费者。
 */

import type { ConfigEvent } from '@/types/configEvent';
import { journal, type JournalEvent } from '@/utils/hostClient';
import { createLogger } from '@/utils/logger';

const log = createLogger('wsService');

// ============================================================================
// 事件类型定义（与 Rust WsEvent 枚举对应）
// ============================================================================

export interface WsObsycCallbackPayload {
  instance_id?: string;
  message: string;
  details: string;
}

export interface HarvestSessionCommitPayload {
  v: 1;
  event_id: string;
  kind: 'harvest.session_committed';
  occurred_at: string;
  instance_id: string;
  run_id: string;
  gap: boolean;
  data: {
    account_ref: string;
    day_key: string;
    session_id: string;
    revision: number;
    scene: 'fish' | 'shore' | 'insect';
    reason: 'catch' | 'progress' | 'upgrade' | 'finish' | 'rollover' | 'correction';
    status: 'running' | 'completed' | 'interrupted' | 'stopped';
    stats: Record<string, number> & { catches: number };
  };
}

export interface WsAgentOutputPayload {
  instance_id: string;
  stream: string;
  line: string;
}

export type WsMessage =
  | { type: JournalEvent }
  | { type: 'obsyc-callback'; payload: WsObsycCallbackPayload }
  | { type: 'obsyc-agent-output'; payload: WsAgentOutputPayload }
  | { type: 'obsyc-agent-event'; payload: unknown }
  | { type: 'harvest-session-committed'; payload: HarvestSessionCommitPayload }
  | { type: 'config-changed'; payload: ConfigEvent }
  | { type: 'state-changed'; payload: { instance_id: string; kind: string } };

// ============================================================================
// 订阅者类型
// ============================================================================

type ObsycCallbackHandler = (message: string, details: string, instanceId?: string) => void;
type AgentOutputHandler = (instanceId: string, stream: string, line: string) => void;
type AgentEventHandler = (payload: unknown) => void;
type HarvestSessionCommitHandler = (payload: HarvestSessionCommitPayload) => void;
type ConfigChangedHandler = (event: ConfigEvent) => void;
type StateChangedHandler = (instanceId: string, kind: string) => void;
type ConnectionStatusHandler = (connected: boolean) => void;

// ============================================================================
// 内部状态
// ============================================================================

const HEARTBEAT_INTERVAL_MS = 3000;
const HEARTBEAT_TIMEOUT_MS = 5000;

let ws: WebSocket | null = null;
let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
let heartbeatTimer: ReturnType<typeof setInterval> | null = null;
let reconnectDelay = 1000;
let stopped = false;
let active = false;

const obsycCallbackHandlers = new Set<ObsycCallbackHandler>();
const agentOutputHandlers = new Set<AgentOutputHandler>();
const agentEventHandlers = new Set<AgentEventHandler>();
const harvestCommitHandlers = new Set<HarvestSessionCommitHandler>();
const configChangedHandlers = new Set<ConfigChangedHandler>();
const stateChangedHandlers = new Set<StateChangedHandler>();
const connectionStatusHandlers = new Set<ConnectionStatusHandler>();
const proxyUpgradeHandlers = new Set<(blocked: boolean) => void>();

/** 当前是否处于已连接状态（用于去重通知） */
let currentlyConnected = false;
/** 是否曾经成功连接过（首次连接前不弹断开提示） */
let hasEverConnected = false;
/** 是否发生过一次意外断连（供晚注册的订阅者恢复当前断连态） */
let hasUnexpectedDisconnect = false;
/** 连续握手失败次数，用于区分后端断开与反代未透传 WebSocket 升级 */
let failedAttempts = 0;
/** 反向代理阻断 WebSocket 升级，但 HTTP 接口仍可用 */
let proxyUpgradeBlocked = false;

function notifyProxyUpgradeBlocked(blocked: boolean) {
  if (proxyUpgradeBlocked === blocked) return;
  proxyUpgradeBlocked = blocked;
  for (const handler of [...proxyUpgradeHandlers]) {
    try {
      handler(blocked);
    } catch (error) {
      log.warn('WebSocket proxy-upgrade 订阅者执行异常:', error);
    }
  }
}

let heartbeatSeq = 0;
let heartbeatInFlight = false;

function stopHeartbeatPolling() {
  if (heartbeatTimer) {
    clearInterval(heartbeatTimer);
    heartbeatTimer = null;
  }
  // Invalidate any in-flight response so it cannot overwrite a newer state.
  heartbeatSeq += 1;
  heartbeatInFlight = false;
}

/**
 * Re-check HTTP reachability on every heartbeat while WS is down, so a proxy
 * upgrade suppression is cleared as soon as HTTP becomes unreachable again.
 * Requests are serialized with a sequence guard to prevent overlapping stale responses.
 */
function pollHttpReachability() {
  if (currentlyConnected || stopped || typeof fetch === 'undefined') {
    stopHeartbeatPolling();
    return;
  }
  if (heartbeatInFlight) return;
  const seq = ++heartbeatSeq;
  heartbeatInFlight = true;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), HEARTBEAT_TIMEOUT_MS);
  void fetch('/api/heartbeat', { cache: 'no-store', signal: controller.signal })
    .then(response => {
      if (seq !== heartbeatSeq || currentlyConnected || stopped) return;
      if (response.ok && !hasEverConnected) {
        log.warn('HTTP 可达但 WebSocket 升级失败：请确认反向代理完整透传 Connection/Upgrade 请求头');
        notifyProxyUpgradeBlocked(true);
      } else {
        notifyProxyUpgradeBlocked(false);
      }
      if (response.status === 401) window.location.reload();
    })
    .catch(() => {
      if (seq === heartbeatSeq && !currentlyConnected && !stopped) {
        notifyProxyUpgradeBlocked(false);
      }
    })
    .finally(() => {
      clearTimeout(timeout);
      if (seq === heartbeatSeq) heartbeatInFlight = false;
    });
}

function startHeartbeatPolling() {
  if (heartbeatTimer || stopped || typeof fetch === 'undefined') return;
  pollHttpReachability();
  heartbeatTimer = setInterval(pollHttpReachability, HEARTBEAT_INTERVAL_MS);
}

function safeInvoke<T extends unknown[]>(
  handlers: Set<(...args: T) => void>,
  label: string,
  ...args: T
) {
  for (const handler of [...handlers]) {
    try {
      handler(...args);
    } catch (error) {
      log.warn(`WebSocket ${label} 订阅者执行异常:`, error);
    }
  }
}

function unbindSocket(socket: WebSocket) {
  socket.removeEventListener('open', onOpen);
  socket.removeEventListener('close', onClose);
  socket.removeEventListener('error', onError);
  socket.removeEventListener('message', onMessage);
}

function notifyConnectionStatus(connected: boolean, force = false) {
  const changed = connected !== currentlyConnected;
  currentlyConnected = connected;
  if (connected) {
    hasEverConnected = true;
    hasUnexpectedDisconnect = false;
  }
  if (!changed && !force) return;
  safeInvoke(connectionStatusHandlers, 'connection-status', connected);
}

// ============================================================================
// WebSocket URL 推算
// ============================================================================

function getWsUrl(): string {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocol}//${window.location.host}/api/ws`;
}

// ============================================================================
// 连接管理
// ============================================================================

function scheduleReconnect() {
  if (stopped) return;
  if (reconnectTimer) return;

  log.info(`WebSocket 将在 ${reconnectDelay}ms 后重连...`);
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    connect();
  }, reconnectDelay);

  // 指数退避：1s → 2s → 4s → 8s → ... → 最长 30s
  reconnectDelay = Math.min(reconnectDelay * 2, 30000);
}

function onOpen(event: Event) {
  if (event.currentTarget !== ws) return;

  log.info('WebSocket 已连接');
  stopHeartbeatPolling();
  reconnectDelay = 1000;
  failedAttempts = 0;
  notifyProxyUpgradeBlocked(false);

  if (hasEverConnected && !currentlyConnected) {
    log.info('后端恢复，刷新页面以重新同步状态');
    window.location.reload();
    return;
  }

  notifyConnectionStatus(true);
}

function onClose(event: CloseEvent) {
  const socket = event.currentTarget as WebSocket | null;
  if (!socket || socket !== ws) return;

  unbindSocket(socket);
  ws = null;
  currentlyConnected = false;
  if (!stopped) {
    log.warn(`WebSocket 断开 (code=${event.code})，准备重连`);
    failedAttempts += 1;
    const shouldForceNotify = !hasUnexpectedDisconnect;
    hasUnexpectedDisconnect = true;
    notifyConnectionStatus(false, shouldForceNotify);
    scheduleReconnect();
    if (hasEverConnected || failedAttempts >= 2) {
      startHeartbeatPolling();
    }
  }
}

function onError(event: Event) {
  if (event.currentTarget !== ws) return;
  // 错误通常紧接着 onClose，不需要额外处理
  log.debug('WebSocket 发生错误');
}

function onMessage(event: MessageEvent) {
  if (event.currentTarget !== ws) return;

  let msg: WsMessage;
  try {
    msg = JSON.parse(event.data as string) as WsMessage;
  } catch {
    log.warn('收到无法解析的 WS 消息:', event.data);
    return;
  }

  switch (msg.type) {
    case 'obsyc-callback':
      safeInvoke(
        obsycCallbackHandlers, 'obsyc-callback', msg.payload.message, msg.payload.details, msg.payload.instance_id,
      );
      break;
    case 'obsyc-agent-output':
      safeInvoke(
        agentOutputHandlers,
        'obsyc-agent-output',
        msg.payload.instance_id,
        msg.payload.stream,
        msg.payload.line,
      );
      break;
    case 'obsyc-agent-event':
      safeInvoke(agentEventHandlers, 'obsyc-agent-event', msg.payload);
      break;
    case 'harvest-session-committed':
      safeInvoke(harvestCommitHandlers, 'harvest-session-committed', msg.payload);
      break;
    case 'config-changed':
      safeInvoke(configChangedHandlers, 'config-changed', msg.payload);
      break;
    case 'state-changed':
      safeInvoke(stateChangedHandlers, 'state-changed', msg.payload.instance_id, msg.payload.kind);
      break;
    default: {
      const waiting = journal.get(msg.type);
      if (waiting) safeInvoke(waiting, msg.type);
      else log.debug('收到未知 WS 消息类型:', msg.type);
    }
  }
}

// ============================================================================
// 公开 API
// ============================================================================

/** 建立 WebSocket 连接（幂等：已连接则忽略）*/
export function connect(): void {
  if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
    return;
  }

  if (reconnectTimer) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }

  if (ws) {
    unbindSocket(ws);
    ws = null;
  }

  stopped = false;
  active = true;
  const url = getWsUrl();
  log.info('连接 WebSocket:', url);

  ws = new WebSocket(url);
  ws.addEventListener('open', onOpen);
  ws.addEventListener('close', onClose);
  ws.addEventListener('error', onError);
  ws.addEventListener('message', onMessage);
}

/** 主动断开并停止自动重连 */
export function disconnect(): void {
  stopped = true;
  active = false;
  currentlyConnected = false;
  hasEverConnected = false;
  hasUnexpectedDisconnect = false;
  stopHeartbeatPolling();
  reconnectDelay = 1000;
  failedAttempts = 0;
  notifyProxyUpgradeBlocked(false);
  if (reconnectTimer) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
  if (ws) {
    const socket = ws;
    ws = null;
    unbindSocket(socket);
    socket.close();
  }
}

/** 返回当前连接状态 */
export function isConnected(): boolean {
  return ws?.readyState === WebSocket.OPEN;
}

/**
 * 页面切回前台或网络恢复时立即检查连接：
 * 若已启用连接且当前断开（含处于指数退避等待中），取消退避并立即尝试重连。
 */
export function ensureConnected(): void {
  if (!active || stopped) return;
  if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
    return;
  }
  reconnectDelay = 1000;
  connect();
}

// ============================================================================
// 订阅 API（返回取消订阅函数，与 Tauri unlisten 模式对齐）
// ============================================================================

/** 订阅 obsyc-callback 事件，返回取消订阅函数 */
export function onObsycCallback(handler: ObsycCallbackHandler): () => void {
  obsycCallbackHandlers.add(handler);
  return () => obsycCallbackHandlers.delete(handler);
}

/** 订阅 obsyc-agent-output 事件，返回取消订阅函数 */
export function onAgentOutput(handler: AgentOutputHandler): () => void {
  agentOutputHandlers.add(handler);
  return () => agentOutputHandlers.delete(handler);
}

/** 订阅 Agent 结构化业务事件，返回取消订阅函数 */
export function onAgentEvent(handler: AgentEventHandler): () => void {
  agentEventHandlers.add(handler);
  return () => agentEventHandlers.delete(handler);
}

/** Versioned snapshots committed by the resident harvest and fishing ledgers. */
export function onHarvestSessionCommitted(handler: HarvestSessionCommitHandler): () => void {
  harvestCommitHandlers.add(handler);
  return () => harvestCommitHandlers.delete(handler);
}

/** 订阅 config-changed 事件，返回取消订阅函数 */
export function onConfigChanged(handler: ConfigChangedHandler): () => void {
  configChangedHandlers.add(handler);
  return () => configChangedHandlers.delete(handler);
}

/** 订阅 state-changed 事件，返回取消订阅函数 */
export function onStateChanged(handler: StateChangedHandler): () => void {
  stateChangedHandlers.add(handler);
  return () => stateChangedHandlers.delete(handler);
}

/**
 * 订阅「HTTP 正常但反向代理未透传 WebSocket 升级」状态。
 * 该场景下不应显示「与后端服务的连接已中断」提示，因为业务 API 仍可用。
 */
export function onProxyUpgradeBlocked(handler: (blocked: boolean) => void): () => void {
  proxyUpgradeHandlers.add(handler);
  if (proxyUpgradeBlocked) {
    try {
      handler(true);
    } catch (error) {
      log.warn('WebSocket proxy-upgrade 初始回放异常:', error);
    }
  }
  return () => proxyUpgradeHandlers.delete(handler);
}

/** 订阅连接状态变更（connected: true/false），返回取消订阅函数 */
export function onConnectionStatus(handler: ConnectionStatusHandler): () => void {
  connectionStatusHandlers.add(handler);
  if (currentlyConnected || hasUnexpectedDisconnect) {
    try {
      handler(currentlyConnected);
    } catch (error) {
      log.warn('WebSocket connection-status 初始回放异常:', error);
    }
  }
  return () => connectionStatusHandlers.delete(handler);
}
